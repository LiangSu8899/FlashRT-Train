// The backward of the decoder (models/qwen3_5/update.h) against a host's gradients of the update's loss
// (tools/hosts/transformers/dump_gradients_qwen3_5.py: reference_grads_stream_bfloat16.safetensors in the
// checkpoint's directory).
//   test_lm_update <checkpoint dir> [shares=1] [reference_grads_float32.safetensors]
//       shares 2: the model cut in two on the current device; with the host's fp32 gradients given, the chain's
//       gradients and the host's stream-profile ones are both read against them
// First every piece starts from the reference's own adjoint at its output, so a piece is read alone:
//   forward   the loss and the scored log-probabilities (the host's forward is the same function, other rounding);
//   head      the gradient at the logits -> the final states' adjoint, lm_head's gradient;
//   norm      the final norm -> the last layer's output adjoint, norm.weight's gradient;
//   mlp       every layer's MLP half -> the adjoint between the layer's halves, the half's four gradients;
//   attention every full-attention layer's first half -> the layer's input adjoint, the half's gradients;
//   delta     every Gated DeltaNet layer's first half -> the same;
// then the pieces run in a chain from the loss to the token embeddings' gradient.
// The numbers are rel-L2 distances. The scale they are read on is the distance of the host's own stream-profile
// gradients from its fp32 ones, which the dump prints (and the third argument reads next to this backward's). The
// bound (0.05) catches a wrong formula, which gives a distance near 1.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "models/qwen3_5/update.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<float> floats(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e) throw std::runtime_error("reference: no tensor " + name);
  std::vector<float> v(static_cast<size_t>(numel(e->shape)));
  if (e->dtype == DType::F32) {
    std::memcpy(v.data(), f.data(*e), v.size() * 4);
  } else if (e->dtype == DType::BF16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(f.data(*e));
    for (size_t i = 0; i < v.size(); ++i) v[i] = from_bf16(src[i]);
  } else {
    throw std::runtime_error("reference: " + name + " is not a float tensor");
  }
  return v;
}

std::vector<int64_t> ints(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != DType::I64) throw std::runtime_error("reference: no int64 tensor " + name);
  std::vector<int64_t> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * 8);
  return v;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) return 1e30;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    num += d * d;
    den += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

DeviceBuffer upload(const std::vector<float>& host) {
  DeviceBuffer b(host.size() * 4);
  copy_host_to_device(b.data(), host.data(), host.size() * 4);
  return b;
}

std::vector<float> download(const float* device, size_t n) {
  cuda_synchronize();
  std::vector<float> host(n);
  copy_device_to_host(host.data(), device, n * 4);
  return host;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <checkpoint dir> [shares=1] [reference_grads_float32.safetensors]\n", argv[0]);
    return 2;
  }
  try {
    const std::string dir = argv[1];
    const int shares = argc > 2 ? std::atoi(argv[2]) : 1;
    const double bound = 0.05;
    SafetensorsFile ref(dir + "/reference_grads_stream_bfloat16.safetensors");
    const std::vector<int64_t> ids = ints(ref, "input_ids"), pos4 = ints(ref, "position_ids"), targets = ints(ref, "targets"), head_ids = ints(ref, "head_ids");
    const std::vector<float> advantages = floats(ref, "advantages"), head_lq = floats(ref, "head_log_probs");
    const int64_t n = static_cast<int64_t>(ids.size()), k = static_cast<int64_t>(head_ids.size()) / n;
    const SafetensorsEntry* ge = ref.find("generated");
    std::vector<uint8_t> generated(static_cast<size_t>(n));
    std::memcpy(generated.data(), ref.data(*ge), generated.size());
    const std::vector<int> devices = shares == 2 ? std::vector<int>{current_device(), current_device()} : std::vector<int>{};
    qwen3_5::Rollout rollout(dir, 1, 1024, 0, qwen3_5::Profile::fp32_stream, devices);
    const qwen3_5::Config& c = rollout.config();
    const int64_t H = c.hidden, L = c.layers;
    std::printf("shares %lld, %lld rows, %lld layers, a head of %lld\n", static_cast<long long>(rollout.shares()), static_cast<long long>(n), static_cast<long long>(L),
                static_cast<long long>(k));

    // the forward, the stream kept at its boundaries
    std::map<std::string, std::vector<float>> kept;
    rollout.tap = [&](const std::string& name, const void* data, DType dtype, int64_t rows, int64_t dim) {
      if (name == "logits" || name == "final") return;
      cuda_synchronize();
      std::vector<float> v(static_cast<size_t>(rows * dim));
      if (dtype == DType::F32) {
        copy_device_to_host(v.data(), data, v.size() * 4);
      } else {
        std::vector<uint16_t> b(v.size());
        copy_device_to_host(b.data(), data, b.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) v[i] = from_bf16(b[i]);
      }
      kept[name] = std::move(v);
    };
    std::vector<int64_t> pos(pos4.begin() + n, pos4.end());
    rollout.append({{0, n, ids.data(), pos.data()}});
    rollout.tap = nullptr;
    const std::vector<float> lp = rollout.log_probs(targets), lph = rollout.log_probs_at(head_ids, k);

    // the loss and its gradient at the logits: dense[row] * p but for the listed places
    double count = 0.0, loss = 0.0;
    for (int64_t r = 0; r < n; ++r) count += generated[static_cast<size_t>(r)];
    std::vector<float> dense(static_cast<size_t>(n)), values;
    std::vector<int32_t> rows;
    std::vector<int64_t> tokens;
    for (int64_t r = 0; r < n; ++r) {
      const double scale = generated[static_cast<size_t>(r)] * static_cast<double>(advantages[static_cast<size_t>(r)]) / count;
      double p_mass = 0.0, q_mass = 0.0;
      for (int64_t j = 0; j < k; ++j) {
        p_mass += std::exp(static_cast<double>(lph[static_cast<size_t>(r * k + j)]));
        q_mass += std::exp(static_cast<double>(head_lq[static_cast<size_t>(r * k + j)]));
      }
      const double rho = std::max(1.0 - q_mass, 1e-6) / std::max(1.0 - p_mass, 1e-6);
      double centering = 0.0, residual_sum = 0.0;
      std::map<int64_t, double> place;  // token -> what the entry adds to the dense value
      place[targets[static_cast<size_t>(r)]] -= scale;
      for (int64_t j = 0; j < k; ++j) {
        const double lpj = lph[static_cast<size_t>(r * k + j)];
        const double residual = std::exp(static_cast<double>(head_lq[static_cast<size_t>(r * k + j)])) - rho * std::exp(lpj);
        centering += residual * lpj;
        residual_sum += residual;
        place[head_ids[static_cast<size_t>(r * k + j)]] += scale * residual;
      }
      loss += scale * (-static_cast<double>(lp[static_cast<size_t>(r)]) + centering);
      dense[static_cast<size_t>(r)] = static_cast<float>(scale * (1.0 - residual_sum));
      for (const auto& [token, add] : place) {
        // p at the place, from the scored log-probabilities
        double logp = lp[static_cast<size_t>(r)];
        if (token != targets[static_cast<size_t>(r)])
          for (int64_t j = 0; j < k; ++j)
            if (head_ids[static_cast<size_t>(r * k + j)] == token) logp = lph[static_cast<size_t>(r * k + j)];
        rows.push_back(static_cast<int32_t>(r));
        tokens.push_back(token);
        values.push_back(static_cast<float>(static_cast<double>(dense[static_cast<size_t>(r)]) * std::exp(logp) + add));
      }
    }
    char text[400];
    const std::vector<float> ref_loss = floats(ref, "loss");
    std::snprintf(text, sizeof text, "forward: loss %+.6f (the host's %+.6f), the targets' log-probabilities rel-L2 %.2e, the heads' %.2e", loss, ref_loss[0],
                  rel_l2(lp, floats(ref, "log_probs")), rel_l2(lph, floats(ref, "head_log_probs_model")));
    expect(std::fabs(loss - ref_loss[0]) < 5e-3 && rel_l2(lp, floats(ref, "log_probs")) < bound, text);

    qwen3_5::Update update(rollout);
    // a share's slices of a gradient put together: rows (cut 0) or columns (cut 1) in share order
    auto whole = [&](const std::string& name, int cut, int64_t first_dim, int64_t second_dim) {
      if (rollout.shares() == 1 || cut < 0) return update.grad_host(0, name);
      const std::vector<float> a = update.grad_host(0, name), b = update.grad_host(1, name);
      std::vector<float> out;
      if (cut == 0) {
        out = a;
        out.insert(out.end(), b.begin(), b.end());
      } else {
        const int64_t half = second_dim / 2;
        out.resize(static_cast<size_t>(first_dim * second_dim));
        for (int64_t r = 0; r < first_dim; ++r)
          for (int64_t col = 0; col < second_dim; ++col)
            out[static_cast<size_t>(r * second_dim + col)] = col < half ? a[static_cast<size_t>(r * half + col)] : b[static_cast<size_t>(r * half + col - half)];
      }
      return out;
    };

    // a parameter's gradient in the checkpoint's layout, from the shares' slices
    using Named = std::vector<std::pair<std::string, std::vector<float>>>;
    auto mlp_grads = [&](int64_t i) {
      const std::string base = "layers." + std::to_string(i) + ".";
      return Named{{base + "mlp.gate_proj.weight", whole(base + "mlp.gate_proj.weight", 0, c.intermediate, H)},
                   {base + "mlp.up_proj.weight", whole(base + "mlp.up_proj.weight", 0, c.intermediate, H)},
                   {base + "mlp.down_proj.weight", whole(base + "mlp.down_proj.weight", 1, H, c.intermediate)},
                   {base + "post_attention_layernorm.weight", update.grad_host(0, base + "post_attention_layernorm.weight")}};
    };
    auto attention_grads = [&](int64_t i) {
      const std::string layer = "layers." + std::to_string(i) + ".", base = layer + "self_attn.";
      const int64_t S = rollout.shares(), hd = c.head_dim, Hq = c.heads / S, Hk = c.kv_heads / S, q_row = Hq * hd, kv_row = Hk * hd;
      // the stacked projections' gradient, a share's rows [query | gate | key | value]: q_proj [head][query | gate], k_proj, v_proj
      std::vector<float> q_proj(static_cast<size_t>(c.heads * 2 * hd * H)), k_proj(static_cast<size_t>(c.kv_heads * hd * H)), v_proj(k_proj.size());
      std::vector<float> q_norm(static_cast<size_t>(hd), 0.0f), k_norm(static_cast<size_t>(hd), 0.0f);
      for (int64_t p = 0; p < S; ++p) {
        const std::vector<float> st = update.grad_host(p, base + "in_proj");
        for (int64_t hh = 0; hh < Hq; ++hh) {
          const int64_t head = p * Hq + hh;
          std::memcpy(&q_proj[static_cast<size_t>(head * 2 * hd * H)], &st[static_cast<size_t>(hh * hd * H)], static_cast<size_t>(hd * H) * 4);
          std::memcpy(&q_proj[static_cast<size_t>((head * 2 + 1) * hd * H)], &st[static_cast<size_t>((q_row + hh * hd) * H)], static_cast<size_t>(hd * H) * 4);
        }
        std::memcpy(&k_proj[static_cast<size_t>(p * kv_row * H)], &st[static_cast<size_t>(2 * q_row * H)], static_cast<size_t>(kv_row * H) * 4);
        std::memcpy(&v_proj[static_cast<size_t>(p * kv_row * H)], &st[static_cast<size_t>((2 * q_row + kv_row) * H)], static_cast<size_t>(kv_row * H) * 4);
        const std::vector<float> qn = update.grad_host(p, base + "q_norm.weight"), kn = update.grad_host(p, base + "k_norm.weight");
        for (int64_t e = 0; e < hd; ++e) q_norm[static_cast<size_t>(e)] += qn[static_cast<size_t>(e)], k_norm[static_cast<size_t>(e)] += kn[static_cast<size_t>(e)];
      }
      return Named{{base + "q_proj.weight", q_proj}, {base + "k_proj.weight", k_proj}, {base + "v_proj.weight", v_proj},
                   {base + "o_proj.weight", whole(base + "o_proj.weight", 1, H, c.heads * hd)}, {base + "q_norm.weight", q_norm}, {base + "k_norm.weight", k_norm},
                   {layer + "input_layernorm.weight", update.grad_host(0, layer + "input_layernorm.weight")}};
    };
    auto delta_grads = [&](int64_t i) {
      const std::string layer = "layers." + std::to_string(i) + ".", base = layer + "linear_attn.";
      const int64_t S = rollout.shares(), KH = c.key_heads / S, VH = c.value_heads / S, kd = KH * 128, vd = VH * 128, C = 2 * kd + vd, W = c.conv_width;
      const int64_t KD = c.key_dim(), VD = c.value_dim(), CC = 2 * KD + VD;
      // a share's rows [q | k | v | z | b | a] of the stacked projections and its q | k | v channels of the convolution
      std::vector<float> qkv(static_cast<size_t>(CC * H)), pz(static_cast<size_t>(VD * H)), pb(static_cast<size_t>(c.value_heads * H)), pa(pb.size());
      std::vector<float> conv(static_cast<size_t>(CC * W)), nw(128, 0.0f), a_log, dt_bias;
      for (int64_t p = 0; p < S; ++p) {
        const std::vector<float> st = update.grad_host(p, base + "in_proj"), cw = update.grad_host(p, base + "conv1d.weight");
        const int64_t to[3] = {p * kd, KD + p * kd, 2 * KD + p * vd}, from[3] = {0, kd, 2 * kd}, count[3] = {kd, kd, vd};
        for (int piece = 0; piece < 3; ++piece) {
          std::memcpy(&qkv[static_cast<size_t>(to[piece] * H)], &st[static_cast<size_t>(from[piece] * H)], static_cast<size_t>(count[piece] * H) * 4);
          std::memcpy(&conv[static_cast<size_t>(to[piece] * W)], &cw[static_cast<size_t>(from[piece] * W)], static_cast<size_t>(count[piece] * W) * 4);
        }
        std::memcpy(&pz[static_cast<size_t>(p * vd * H)], &st[static_cast<size_t>(C * H)], static_cast<size_t>(vd * H) * 4);
        std::memcpy(&pb[static_cast<size_t>(p * VH * H)], &st[static_cast<size_t>((C + vd) * H)], static_cast<size_t>(VH * H) * 4);
        std::memcpy(&pa[static_cast<size_t>(p * VH * H)], &st[static_cast<size_t>((C + vd + VH) * H)], static_cast<size_t>(VH * H) * 4);
        const std::vector<float> n1 = update.grad_host(p, base + "norm.weight"), a1 = update.grad_host(p, base + "A_log"), d1 = update.grad_host(p, base + "dt_bias");
        for (size_t e = 0; e < 128; ++e) nw[e] += n1[e];
        a_log.insert(a_log.end(), a1.begin(), a1.end());
        dt_bias.insert(dt_bias.end(), d1.begin(), d1.end());
      }
      return Named{{base + "in_proj_qkv.weight", qkv}, {base + "in_proj_z.weight", pz}, {base + "in_proj_b.weight", pb}, {base + "in_proj_a.weight", pa},
                   {base + "conv1d.weight", conv}, {base + "out_proj.weight", whole(base + "out_proj.weight", 1, H, VD)}, {base + "norm.weight", nw}, {base + "A_log", a_log},
                   {base + "dt_bias", dt_bias}, {layer + "input_layernorm.weight", update.grad_host(0, layer + "input_layernorm.weight")}};
    };
    // a piece's line: its adjoint and every gradient against the reference's
    auto report = [&](const std::string& what, double adjoint, const Named& grads) {
      std::string line = what + ": adjoint rel-L2 " + std::to_string(adjoint).substr(0, 7) + "; gradients:";
      bool ok = adjoint < bound;
      for (const auto& [name, got] : grads) {
        const double r = rel_l2(got, floats(ref, "grad." + name));
        std::snprintf(text, sizeof text, " %s %.2e", name.substr(name.rfind('.', name.size() - 8) + 1).c_str(), r);
        line += text;
        ok = ok && r < bound;
      }
      expect(ok, line);
    };
    auto stream_of = [&](int64_t i) -> const std::vector<float>& { return kept.at(i < 0 ? std::string("embed") : "layer_" + std::to_string(i)); };
    auto mid_of = [&](int64_t i) {
      const std::vector<float>& x_in = stream_of(i - 1);
      const std::vector<float>& mix = kept.at("mix_" + std::to_string(i));
      std::vector<float> x_mid(x_in.size());
      for (size_t j = 0; j < x_mid.size(); ++j) x_mid[j] = x_in[j] + mix[j];
      return x_mid;
    };
    const size_t stream_floats = static_cast<size_t>(n * H);

    // every piece alone, from the reference's adjoint at its output
    {
      const float* g_final_d = update.head(dense, rows, tokens, values);
      report("head", rel_l2(download(g_final_d, stream_floats), floats(ref, "g_final")), Named{{"lm_head.weight", whole("lm_head.weight", 0, c.vocab, H)}});
      const DeviceBuffer x = upload(stream_of(L - 1)), g = upload(floats(ref, "g_final"));
      DeviceBuffer gx(stream_floats * 4);
      update.final_norm(static_cast<const float*>(x.data()), static_cast<const float*>(g.data()), static_cast<float*>(gx.data()));
      report("final norm", rel_l2(download(static_cast<const float*>(gx.data()), stream_floats), floats(ref, "g_layer_" + std::to_string(L - 1))),
             Named{{"norm.weight", update.grad_host(0, "norm.weight")}});
    }
    for (int64_t i = 0; i < L; ++i) {
      const std::string in_name = i == 0 ? std::string("embed") : "layer_" + std::to_string(i - 1);
      DeviceBuffer out(stream_floats * 4);
      {
        const DeviceBuffer x = upload(mid_of(i)), g = upload(floats(ref, "g_layer_" + std::to_string(i)));
        update.mlp_half(i, static_cast<const float*>(x.data()), static_cast<const float*>(g.data()), static_cast<float*>(out.data()));
        report("mlp " + std::to_string(i), rel_l2(download(static_cast<const float*>(out.data()), stream_floats), floats(ref, "g_mix_" + std::to_string(i))), mlp_grads(i));
      }
      const DeviceBuffer x = upload(stream_of(i - 1)), g = upload(floats(ref, "g_mix_" + std::to_string(i)));
      const bool full = c.full_attention[static_cast<size_t>(i)];
      if (full) {
        update.attention_half(i, static_cast<const float*>(x.data()), static_cast<const float*>(g.data()), static_cast<float*>(out.data()));
      } else {
        update.delta_half(i, static_cast<const float*>(x.data()), static_cast<const float*>(g.data()), static_cast<float*>(out.data()));
      }
      report((full ? "attention " : "delta ") + std::to_string(i), rel_l2(download(static_cast<const float*>(out.data()), stream_floats), floats(ref, "g_" + in_name)),
             full ? attention_grads(i) : delta_grads(i));
    }

    // the pieces in a chain, from the loss to the embeddings: every gradient of the decoder against the reference's
    {
      update.zero();
      const float* g_final_d = update.head(dense, rows, tokens, values);
      DeviceBuffer g(stream_floats * 4), g_mid(stream_floats * 4);
      {
        const DeviceBuffer x = upload(stream_of(L - 1));
        update.final_norm(static_cast<const float*>(x.data()), g_final_d, static_cast<float*>(g.data()));
      }
      for (int64_t i = L - 1; i >= 0; --i) {
        const DeviceBuffer x_mid = upload(mid_of(i)), x_in = upload(stream_of(i - 1));
        update.mlp_half(i, static_cast<const float*>(x_mid.data()), static_cast<const float*>(g.data()), static_cast<float*>(g_mid.data()));
        if (c.full_attention[static_cast<size_t>(i)]) {
          update.attention_half(i, static_cast<const float*>(x_in.data()), static_cast<const float*>(g_mid.data()), static_cast<float*>(g.data()));
        } else {
          update.delta_half(i, static_cast<const float*>(x_in.data()), static_cast<const float*>(g_mid.data()), static_cast<float*>(g.data()));
        }
      }
      update.embeddings(ids, static_cast<const float*>(g.data()));
      Named all{{"lm_head.weight", whole("lm_head.weight", 0, c.vocab, H)}, {"norm.weight", update.grad_host(0, "norm.weight")},
                {"embed_tokens.weight", update.grad_host(0, "embed_tokens.weight")}};
      for (int64_t i = 0; i < L; ++i) {
        for (auto& item : mlp_grads(i)) all.push_back(std::move(item));
        for (auto& item : c.full_attention[static_cast<size_t>(i)] ? attention_grads(i) : delta_grads(i)) all.push_back(std::move(item));
      }
      double num = 0.0, den = 0.0, worst = 0.0;
      std::string worst_name;
      for (const auto& [name, got] : all) {
        const std::vector<float> want = floats(ref, "grad." + name);
        double a = 0.0, b = 0.0;
        for (size_t j = 0; j < want.size(); ++j) {
          const double d = static_cast<double>(got[j]) - want[j];
          a += d * d;
          b += static_cast<double>(want[j]) * want[j];
        }
        num += a, den += b;
        if (std::sqrt(a / b) > worst) worst = std::sqrt(a / b), worst_name = name;
      }
      if (argc > 3) {  // the host's fp32 run of the same rows: which of the two bf16 forwards' gradients lies nearer it
        SafetensorsFile full(argv[3]);
        double ours = 0.0, hosts = 0.0, norm = 0.0;
        for (const auto& [name, got] : all) {
          const std::vector<float> want = floats(full, "grad." + name), host = floats(ref, "grad." + name);
          for (size_t j = 0; j < want.size(); ++j) {
            ours += (static_cast<double>(got[j]) - want[j]) * (static_cast<double>(got[j]) - want[j]);
            hosts += (static_cast<double>(host[j]) - want[j]) * (static_cast<double>(host[j]) - want[j]);
            norm += static_cast<double>(want[j]) * want[j];
          }
        }
        std::printf("      against the host's fp32 gradients: this backward %.2e, the host's stream profile %.2e\n", std::sqrt(ours / norm), std::sqrt(hosts / norm));
      }
      const double embed = rel_l2(download(static_cast<const float*>(g.data()), stream_floats), floats(ref, "g_embed"));
      std::snprintf(text, sizeof text, "chain: the embeddings' adjoint rel-L2 %.2e; the %zu gradients together %.2e, the farthest %.2e (%s)", embed, all.size(),
                    std::sqrt(num / den), worst, worst_name.c_str());
      expect(embed < bound && std::sqrt(num / den) < bound && worst < 2 * bound, text);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
