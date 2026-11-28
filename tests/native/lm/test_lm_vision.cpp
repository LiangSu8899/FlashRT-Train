// The Qwen3.5-family image tower (models/qwen3_5/vision.h) against a reference of its stages
// (tools/hosts/transformers/dump_reference_lm_vision.py, or a host's dump in the same layout), and the property it claims.
//   test_lm_vision <model_dir> <reference.safetensors> [device=0] [reps=0]
// accuracy   every stage's output against the reference, rel-L2 (the reference in fp64 or a host's fp32: the
//            tower's fp32 arithmetic leaves about 1e-6 a product; a bound of 1e-3 on the merged rows catches a
//            wrong formula, the printed numbers are the reading);
// rows       an image alone, the images in pairs and in the reverse order == in the call of all, as bits;
// backward   with a reference that has gradients (dump_reference_lm_vision.py --gradients): every parameter's
//            gradient of sum(merged * d_merged) against the reference's (fp64 autograd), rel-L2 (bound 1e-3, the
//            numbers are the reading); the same call twice: the same bits; the images in calls of one (their
//            gradients summed in another order) within 1e-5 of the call of all;
// reps > 0   ms an image for calls of 1, 2 and 4 images (the reference's first image repeated).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/cuda_buffer.h"
#include "core/safetensors.h"
#include "models/qwen3_5/vision.h"

using namespace flashrt_train;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

std::vector<float> floats(const SafetensorsFile& f, const std::string& name) {
  const SafetensorsEntry* e = f.find(name);
  if (!e || e->dtype != DType::F32) throw std::runtime_error("reference: no fp32 tensor " + name);
  std::vector<float> v(static_cast<size_t>(numel(e->shape)));
  std::memcpy(v.data(), f.data(*e), v.size() * 4);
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
  return std::sqrt(num / den);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model_dir> <reference.safetensors> [device=0] [reps=0]\n", argv[0]);
    return 2;
  }
  try {
    const int device = argc > 3 ? std::atoi(argv[3]) : 0, reps = argc > 4 ? std::atoi(argv[4]) : 0;
    qwen3_5::Vision tower(argv[1], device);
    const qwen3_5::VisionConfig& c = tower.config();
    SafetensorsFile ref(argv[2]);
    const std::vector<float> pixels = floats(ref, "pixel_values");
    const SafetensorsEntry* ge = ref.find("grid_thw");
    if (!ge || ge->dtype != DType::I64) throw std::runtime_error("reference: no int64 grid_thw");
    std::vector<int64_t> grid(static_cast<size_t>(numel(ge->shape)));
    std::memcpy(grid.data(), ref.data(*ge), grid.size() * 8);
    const int64_t images = static_cast<int64_t>(grid.size() / 3), P = c.patch_inputs(), O = c.out_hidden;
    std::vector<int64_t> patch_at(static_cast<size_t>(images) + 1, 0), row_at(patch_at.size(), 0);
    for (int64_t i = 0; i < images; ++i) {
      patch_at[static_cast<size_t>(i) + 1] = patch_at[static_cast<size_t>(i)] + grid[3 * i + 1] * grid[3 * i + 2];
      row_at[static_cast<size_t>(i) + 1] = row_at[static_cast<size_t>(i)] + tower.tokens(grid[3 * i + 1], grid[3 * i + 2]);
    }
    std::printf("tower: depth %lld, hidden %lld, heads %lld; %lld images, %lld patches, %lld rows\n", static_cast<long long>(c.depth), static_cast<long long>(c.hidden),
                static_cast<long long>(c.heads), static_cast<long long>(images), static_cast<long long>(patch_at.back()), static_cast<long long>(row_at.back()));

    // accuracy, stage by stage
    std::vector<std::vector<float>> taps;
    std::vector<float> all(static_cast<size_t>(row_at.back() * O));
    tower.taps = &taps;
    tower.encode(pixels.data(), grid.data(), images, all.data());
    tower.taps = nullptr;
    std::printf("stage rel-L2 against the reference:\n  patch_embed %.3e\n", rel_l2(taps.at(0), floats(ref, "patch_embed")));
    double worst = 0.0;
    for (int64_t i = 0; i < c.depth; ++i) {
      char name[32];
      std::snprintf(name, sizeof name, "block%02d", static_cast<int>(i));
      const double r = rel_l2(taps.at(static_cast<size_t>(1 + i)), floats(ref, name));
      worst = std::max(worst, r);
      if (i < 3 || i + 3 >= c.depth || i % 6 == 0) std::printf("  %s     %.3e\n", name, r);
    }
    const double merged = rel_l2(all, floats(ref, "merged"));
    char buf[200];
    std::snprintf(buf, sizeof buf, "accuracy: the merged rows against the reference, rel-L2 %.3e (blocks: worst %.3e; bound 1e-3)", merged, worst);
    expect(merged < 1e-3 && worst < 1e-3, buf);

    // an image's rows from the image alone
    auto same = [&](const std::vector<int64_t>& which, const char* what) {
      std::vector<float> px;
      std::vector<int64_t> g;
      int64_t rows = 0;
      for (const int64_t i : which) {
        px.insert(px.end(), pixels.begin() + patch_at[static_cast<size_t>(i)] * P, pixels.begin() + patch_at[static_cast<size_t>(i) + 1] * P);
        g.insert(g.end(), grid.begin() + 3 * i, grid.begin() + 3 * i + 3);
        rows += row_at[static_cast<size_t>(i) + 1] - row_at[static_cast<size_t>(i)];
      }
      std::vector<float> got(static_cast<size_t>(rows * O));
      tower.encode(px.data(), g.data(), static_cast<int64_t>(which.size()), got.data());
      size_t diff = 0, at = 0;
      for (const int64_t i : which) {
        const size_t n = static_cast<size_t>((row_at[static_cast<size_t>(i) + 1] - row_at[static_cast<size_t>(i)]) * O);
        diff += std::memcmp(got.data() + at, all.data() + row_at[static_cast<size_t>(i)] * O, n * 4) != 0;
        at += n;
      }
      std::snprintf(buf, sizeof buf, "rows: %s == in the call of all (%zu of %zu images differ)", what, diff, which.size());
      expect(diff == 0, buf);
    };
    for (int64_t i = 0; i < images; ++i) same({i}, ("image " + std::to_string(i) + " alone").c_str());
    if (images >= 2) {
      std::vector<int64_t> reversed;
      for (int64_t i = images - 1; i >= 0; --i) reversed.push_back(i);
      same(reversed, "the images in the reverse order");
      same({0, images - 1}, "the first and the last together");
    }

    if (ref.find("d_merged") != nullptr) {
      const std::vector<float> d_merged = floats(ref, "d_merged");
      auto grads = [&]() {
        std::vector<std::vector<float>> out;
        cuda_synchronize();
        for (const auto& [name, count] : tower.parameters()) {
          std::vector<float> g(static_cast<size_t>(count), 0.0f);
          if (const float* d = tower.grad(name)) copy_device_to_host(g.data(), d, g.size() * 4);
          out.push_back(std::move(g));
        }
        return out;
      };
      tower.zero_grads();
      tower.backward(pixels.data(), grid.data(), images, d_merged.data());
      const std::vector<std::vector<float>> all_grads = grads();
      double worst_grad = 0.0;
      std::string worst_name;
      size_t k = 0;
      const bool host = ref.find("grad32.pos_embed.weight") != nullptr;  // an fp32 host's gradients: the reading's other side
      double worst_ratio = 0.0;
      for (const auto& [name, count] : tower.parameters()) {
        const std::vector<float> want = floats(ref, "grad." + name);
        const double r = rel_l2(all_grads[k++], want);
        if (r > worst_grad) worst_grad = r, worst_name = name;
        const double h = host ? rel_l2(floats(ref, "grad32." + name), want) : 0.0;
        if (host) worst_ratio = std::max(worst_ratio, r / std::max(h, 1e-30));
        if (name.starts_with("blocks.0.") || name.starts_with("merger.") || name.starts_with("p")) {
          if (host) {
            std::printf("  grad %-28s %.3e   (an fp32 host %.3e)\n", name.c_str(), r, h);
          } else {
            std::printf("  grad %-28s %.3e\n", name.c_str(), r);
          }
        }
      }
      if (host) std::printf("  the engine's distance from fp64 over the fp32 host's, worst over the parameters: %.2f\n", worst_ratio);
      std::snprintf(buf, sizeof buf, "backward: every parameter's gradient against the reference's, rel-L2 worst %.3e (%s; bound 1e-3), %zu parameters", worst_grad,
                    worst_name.c_str(), all_grads.size());
      expect(worst_grad < 1e-3, buf);
      tower.zero_grads();
      tower.backward(pixels.data(), grid.data(), images, d_merged.data());
      const std::vector<std::vector<float>> again = grads();
      size_t differ = 0;
      for (size_t i = 0; i < again.size(); ++i) differ += std::memcmp(again[i].data(), all_grads[i].data(), again[i].size() * 4) != 0;
      std::snprintf(buf, sizeof buf, "backward: the same call twice, %zu of %zu gradients differ in a bit", differ, again.size());
      expect(differ == 0, buf);
      tower.zero_grads();
      for (int64_t i = 0; i < images; ++i)
        tower.backward(pixels.data() + patch_at[static_cast<size_t>(i)] * P, grid.data() + 3 * i, 1, d_merged.data() + row_at[static_cast<size_t>(i)] * O);
      const std::vector<std::vector<float>> split = grads();
      double worst_split = 0.0;
      for (size_t i = 0; i < split.size(); ++i) worst_split = std::max(worst_split, rel_l2(split[i], all_grads[i]));
      std::snprintf(buf, sizeof buf, "backward: the images a call each, against the call of all: rel-L2 worst %.3e (bound 1e-5)", worst_split);
      expect(worst_split < 1e-5, buf);
      tower.zero_grads();
    }

    if (reps > 0) {
      const int64_t n0 = patch_at[1] * P, r0 = row_at[1] * O;
      for (const int64_t count : {int64_t{1}, int64_t{2}, int64_t{4}}) {
        std::vector<float> px;
        std::vector<int64_t> g;
        for (int64_t i = 0; i < count; ++i) {
          px.insert(px.end(), pixels.begin(), pixels.begin() + n0);
          g.insert(g.end(), grid.begin(), grid.begin() + 3);
        }
        std::vector<float> got(static_cast<size_t>(count * r0));
        std::vector<double> ms;
        for (int r = 0; r < reps + 1; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          tower.encode(px.data(), g.data(), count, got.data());
          if (r > 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("timing: a call of %lld images, %.2f ms (median of %d), %.2f ms an image\n", static_cast<long long>(count), ms[ms.size() / 2], reps,
                    ms[ms.size() / 2] / static_cast<double>(count));
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
