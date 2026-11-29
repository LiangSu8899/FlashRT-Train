// Host-only (no GPU): central finite differences in double verify every analytic backward formula used by the
// device kernels. Loss for each op is L = sum(dy * y) with a random upstream gradient dy.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using Vec = std::vector<double>;
int failures = 0;
std::mt19937_64 rng(12345);

Vec randn(size_t n, double std_dev = 1.0, double mean = 0.0) {
  std::normal_distribution<double> dist(mean, std_dev);
  Vec v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

double dot(const Vec& a, const Vec& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

// Checks analytic gradient `grad` of scalar f w.r.t. `param` against central differences.
void check(const std::string& name, Vec& param, const Vec& grad, const std::function<double()>& f, double h = 1e-6) {
  double worst = 0;
  for (size_t i = 0; i < param.size(); ++i) {
    const double saved = param[i];
    param[i] = saved + h;
    const double up = f();
    param[i] = saved - h;
    const double down = f();
    param[i] = saved;
    const double numeric = (up - down) / (2 * h);
    worst = std::max(worst, std::fabs(numeric - grad[i]) / std::max(1.0, std::fabs(numeric)));
  }
  const bool ok = worst < 2e-6;
  std::printf("[%s] %-28s max_rel_err=%.2e\n", ok ? "PASS" : "FAIL", name.c_str(), worst);
  if (!ok) ++failures;
}

const double kBeta = std::sqrt(2.0 / M_PI), kKappa = 0.044715;

void test_activations() {
  const size_t n = 64;
  Vec x = randn(n, 2.0), dy = randn(n);
  auto gelu = [&]() {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += dy[i] * 0.5 * x[i] * (1 + std::tanh(kBeta * (x[i] + kKappa * x[i] * x[i] * x[i])));
    return s;
  };
  Vec g(n);
  for (size_t i = 0; i < n; ++i) {
    const double t = std::tanh(kBeta * (x[i] + kKappa * x[i] * x[i] * x[i]));
    g[i] = dy[i] * (0.5 * (1 + t) + 0.5 * x[i] * (1 - t * t) * kBeta * (1 + 3 * kKappa * x[i] * x[i]));
  }
  check("gelu_tanh", x, g, gelu);

  auto silu = [&]() {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += dy[i] * x[i] / (1 + std::exp(-x[i]));
    return s;
  };
  for (size_t i = 0; i < n; ++i) {
    const double sg = 1 / (1 + std::exp(-x[i]));
    g[i] = dy[i] * sg * (1 + x[i] * (1 - sg));
  }
  check("silu", x, g, silu);

  // GeGLU in the logistic form: gelu(x) = x / (1 + exp(-2 beta x (1 + kappa x^2))) times u; the gate's gradient is
  // (dy u) (s + x s (1 - s) 2 beta (1 + 3 kappa x^2)) with s the logistic, the up's is dy gelu(x).
  Vec u = randn(n, 1.5);
  auto geglu_logistic = [&]() {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += dy[i] * u[i] * x[i] / (1 + std::exp(-2 * kBeta * x[i] * (1 + kKappa * x[i] * x[i])));
    return s;
  };
  Vec gu(n);
  for (size_t i = 0; i < n; ++i) {
    const double sg = 1 / (1 + std::exp(-2 * kBeta * x[i] * (1 + kKappa * x[i] * x[i])));
    g[i] = dy[i] * u[i] * (sg + x[i] * sg * (1 - sg) * 2 * kBeta * (1 + 3 * kKappa * x[i] * x[i]));
    gu[i] = dy[i] * x[i] * sg;
  }
  check("geglu_logistic gate", x, g, geglu_logistic);
  check("geglu_logistic up", u, gu, geglu_logistic);
}

void test_rms_norms() {
  const size_t rows = 3, dim = 8, len = 3;
  const double eps = 1e-6;
  Vec x = randn(rows * dim, 1.5), w = randn(dim, 0.3), dy = randn(rows * dim);
  auto forward = [&]() {
    double s = 0;
    for (size_t r = 0; r < rows; ++r) {
      double m = 0;
      for (size_t d = 0; d < dim; ++d) m += x[r * dim + d] * x[r * dim + d];
      const double inv = 1 / std::sqrt(m / dim + eps);
      for (size_t d = 0; d < dim; ++d) s += dy[r * dim + d] * x[r * dim + d] * inv * (1 + w[d]);
    }
    return s;
  };
  Vec gx(rows * dim), gw(dim, 0);
  for (size_t r = 0; r < rows; ++r) {
    double m = 0, sgx = 0;
    for (size_t d = 0; d < dim; ++d) m += x[r * dim + d] * x[r * dim + d];
    const double inv = 1 / std::sqrt(m / dim + eps);
    for (size_t d = 0; d < dim; ++d) sgx += dy[r * dim + d] * (1 + w[d]) * x[r * dim + d];
    for (size_t d = 0; d < dim; ++d) {
      gx[r * dim + d] = inv * dy[r * dim + d] * (1 + w[d]) - inv * inv * inv / dim * x[r * dim + d] * sgx;
      gw[d] += dy[r * dim + d] * x[r * dim + d] * inv;
    }
  }
  check("rms_norm(1+w) dx", x, gx, forward);
  check("rms_norm(1+w) dw", w, gw, forward);

  // AdaRMS with per-batch (scale, shift) and gate grad passthrough
  const size_t batch = 2;
  Vec ax = randn(batch * len * dim, 1.2), scale = randn(batch * dim, 0.4), shift = randn(batch * dim, 0.4), ady = randn(batch * len * dim);
  auto ada = [&]() {
    double s = 0;
    for (size_t b = 0; b < batch; ++b)
      for (size_t l = 0; l < len; ++l) {
        const size_t r = b * len + l;
        double m = 0;
        for (size_t d = 0; d < dim; ++d) m += ax[r * dim + d] * ax[r * dim + d];
        const double inv = 1 / std::sqrt(m / dim + eps);
        for (size_t d = 0; d < dim; ++d)
          s += ady[r * dim + d] * (ax[r * dim + d] * inv * (1 + scale[b * dim + d]) + shift[b * dim + d]);
      }
    return s;
  };
  Vec agx(ax.size()), gs(batch * dim, 0), gh(batch * dim, 0);
  for (size_t b = 0; b < batch; ++b)
    for (size_t l = 0; l < len; ++l) {
      const size_t r = b * len + l;
      double m = 0, sgx = 0;
      for (size_t d = 0; d < dim; ++d) m += ax[r * dim + d] * ax[r * dim + d];
      const double inv = 1 / std::sqrt(m / dim + eps);
      for (size_t d = 0; d < dim; ++d) sgx += ady[r * dim + d] * (1 + scale[b * dim + d]) * ax[r * dim + d];
      for (size_t d = 0; d < dim; ++d) {
        const double g = ady[r * dim + d] * (1 + scale[b * dim + d]);
        agx[r * dim + d] = inv * g - inv * inv * inv / dim * ax[r * dim + d] * sgx;
        gs[b * dim + d] += ady[r * dim + d] * ax[r * dim + d] * inv;
        gh[b * dim + d] += ady[r * dim + d];
      }
    }
  check("ada_rms_norm dx", ax, agx, ada);
  check("ada_rms_norm d scale", scale, gs, ada);
  check("ada_rms_norm d shift", shift, gh, ada);
}

void test_layer_norm() {
  const size_t rows = 3, dim = 8;
  const double eps = 1e-6;
  Vec x = randn(rows * dim, 2.0, 0.5), w = randn(dim, 0.5, 1.0), b = randn(dim, 0.2), dy = randn(rows * dim);
  auto forward = [&]() {
    double s = 0;
    for (size_t r = 0; r < rows; ++r) {
      double mean = 0, var = 0;
      for (size_t d = 0; d < dim; ++d) mean += x[r * dim + d];
      mean /= dim;
      for (size_t d = 0; d < dim; ++d) var += (x[r * dim + d] - mean) * (x[r * dim + d] - mean);
      const double inv = 1 / std::sqrt(var / dim + eps);
      for (size_t d = 0; d < dim; ++d) s += dy[r * dim + d] * ((x[r * dim + d] - mean) * inv * w[d] + b[d]);
    }
    return s;
  };
  Vec gx(rows * dim), gw(dim, 0), gb(dim, 0);
  for (size_t r = 0; r < rows; ++r) {
    double mean = 0, var = 0;
    for (size_t d = 0; d < dim; ++d) mean += x[r * dim + d];
    mean /= dim;
    for (size_t d = 0; d < dim; ++d) var += (x[r * dim + d] - mean) * (x[r * dim + d] - mean);
    const double inv = 1 / std::sqrt(var / dim + eps);
    double sum_g = 0, sum_gx = 0;
    for (size_t d = 0; d < dim; ++d) {
      const double g = dy[r * dim + d] * w[d], xh = (x[r * dim + d] - mean) * inv;
      sum_g += g;
      sum_gx += g * xh;
      gw[d] += dy[r * dim + d] * xh;
      gb[d] += dy[r * dim + d];
    }
    for (size_t d = 0; d < dim; ++d) {
      const double g = dy[r * dim + d] * w[d], xh = (x[r * dim + d] - mean) * inv;
      gx[r * dim + d] = inv * (g - sum_g / dim - xh * sum_gx / dim);
    }
  }
  check("layer_norm dx", x, gx, forward);
  check("layer_norm dw", w, gw, forward);
  check("layer_norm db", b, gb, forward);
}

void test_rope() {
  const size_t len = 3, heads = 2, hd = 8, half = hd / 2;
  Vec x = randn(len * heads * hd), cs = randn(len * hd, 0.7), sn = randn(len * hd, 0.7), dy = randn(len * heads * hd);
  auto forward = [&]() {
    double s = 0;
    for (size_t l = 0; l < len; ++l)
      for (size_t h = 0; h < heads; ++h)
        for (size_t d = 0; d < hd; ++d) {
          const size_t i = (l * heads + h) * hd + d;
          const double rot = d < half ? -x[i + half] : x[i - half];
          s += dy[i] * (x[i] * cs[l * hd + d] + rot * sn[l * hd + d]);
        }
    return s;
  };
  Vec gx(x.size());
  for (size_t l = 0; l < len; ++l)
    for (size_t h = 0; h < heads; ++h)
      for (size_t d = 0; d < hd; ++d) {
        const size_t i = (l * heads + h) * hd + d;
        gx[i] = dy[i] * cs[l * hd + d] + (d < half ? dy[i + half] * sn[l * hd + d + half] : -dy[i - half] * sn[l * hd + d - half]);
      }
  check("rope dx", x, gx, forward);
}

void test_softmax() {
  const size_t k_len = 7;
  const double scale = 0.25;
  Vec logits = randn(2 * k_len, 3.0), dp = randn(2 * k_len);
  const std::vector<int> allowed = {1, 0, 1, 1, 0, 1, 1, /* row 2 */ 1, 1, 1, 1, 1, 1, 1};
  auto probs = [&](size_t row, Vec& p) {
    double mx = -1e300, sum = 0;
    for (size_t k = 0; k < k_len; ++k)
      if (allowed[row * k_len + k]) mx = std::max(mx, logits[row * k_len + k] * scale);
    for (size_t k = 0; k < k_len; ++k)
      if (allowed[row * k_len + k]) sum += std::exp(logits[row * k_len + k] * scale - mx);
    for (size_t k = 0; k < k_len; ++k)
      p[k] = allowed[row * k_len + k] ? std::exp(logits[row * k_len + k] * scale - mx) / sum : 0.0;
  };
  auto forward = [&]() {
    double s = 0;
    Vec p(k_len);
    for (size_t row = 0; row < 2; ++row) {
      probs(row, p);
      for (size_t k = 0; k < k_len; ++k) s += dp[row * k_len + k] * p[k];
    }
    return s;
  };
  Vec g(logits.size());
  Vec p(k_len);
  for (size_t row = 0; row < 2; ++row) {
    probs(row, p);
    double d = 0;
    for (size_t k = 0; k < k_len; ++k) d += p[k] * dp[row * k_len + k];
    for (size_t k = 0; k < k_len; ++k) g[row * k_len + k] = allowed[row * k_len + k] ? scale * p[k] * (dp[row * k_len + k] - d) : 0.0;
  }
  check("masked softmax dlogits", logits, g, forward);
}

void test_gated_residual_and_loss() {
  const size_t batch = 2, len = 3, dim = 5;
  Vec x = randn(batch * len * dim), y = randn(batch * len * dim), gate = randn(batch * dim), dy = randn(batch * len * dim);
  auto forward = [&]() {
    double s = 0;
    for (size_t b = 0; b < batch; ++b)
      for (size_t l = 0; l < len; ++l)
        for (size_t d = 0; d < dim; ++d) {
          const size_t i = (b * len + l) * dim + d;
          s += dy[i] * (x[i] + y[i] * gate[b * dim + d]);
        }
    return s;
  };
  Vec gx = dy, gy(y.size()), gg(gate.size(), 0);
  for (size_t b = 0; b < batch; ++b)
    for (size_t l = 0; l < len; ++l)
      for (size_t d = 0; d < dim; ++d) {
        const size_t i = (b * len + l) * dim + d;
        gy[i] = dy[i] * gate[b * dim + d];
        gg[b * dim + d] += dy[i] * y[i];
      }
  check("gated residual dx", x, gx, forward);
  check("gated residual dy", y, gy, forward);
  check("gated residual dgate", gate, gg, forward);

  const size_t n = 24;
  Vec pt = randn(n), p0 = randn(n), a = randn(n), nz = randn(n);
  auto loss = [&]() {  // two squared-error terms: a velocity target (noise - a) and an action target
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += (pt[i] - (nz[i] - a[i])) * (pt[i] - (nz[i] - a[i])) + (p0[i] - a[i]) * (p0[i] - a[i]);
    return s / n;
  };
  Vec gt(n), g0(n);
  for (size_t i = 0; i < n; ++i) {
    gt[i] = 2.0 / n * (pt[i] - (nz[i] - a[i]));
    g0[i] = 2.0 / n * (p0[i] - a[i]);
  }
  check("squared error d pi (velocity target)", pt, gt, loss);
  check("squared error d pi (action target)", p0, g0, loss);
}

void test_matmul() {
  // C = A * B^T, D = P * V: dA = dC * B, dB = dC^T * A, dP = dD * V^T, dV = P^T * dD
  const size_t m = 4, k = 3, n = 5;
  Vec A = randn(m * k), Bm = randn(n * k), dC = randn(m * n);
  auto f = [&]() {
    double s = 0;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < n; ++j) {
        double c = 0;
        for (size_t t = 0; t < k; ++t) c += A[i * k + t] * Bm[j * k + t];
        s += dC[i * n + j] * c;
      }
    return s;
  };
  Vec dA(m * k, 0), dB(n * k, 0);
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j)
      for (size_t t = 0; t < k; ++t) {
        dA[i * k + t] += dC[i * n + j] * Bm[j * k + t];
        dB[j * k + t] += dC[i * n + j] * A[i * k + t];
      }
  check("matmul A*B^T dA", A, dA, f);
  check("matmul A*B^T dB", Bm, dB, f);
  (void)dot;
}

}  // namespace

int main() {
  test_activations();
  test_rms_norms();
  test_layer_norm();
  test_rope();
  test_softmax();
  test_gated_residual_and_loss();
  test_matmul();
  std::printf("backward math %s (%d failures)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
