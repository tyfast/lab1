#include "mlp.h"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>

MLP::MLP(int input_size, const std::vector<int> &hidden_sizes, int output_size,
         double dropout_rate)
    : input_size_(input_size), hidden_sizes_(hidden_sizes),
      output_size_(output_size), dropout_rate_(dropout_rate),
      rng_(std::chrono::steady_clock::now().time_since_epoch().count()),
      uniform_dist_(0.0, 1.0), normal_dist_(0.0, 0.1) {

  const size_t num_layers = hidden_sizes_.size() + 1; // 隐藏层 + 输出层
  weights_.resize(num_layers);
  biases_.resize(num_layers);
  layer_input_sizes_.resize(num_layers);
  layer_output_sizes_.resize(num_layers);

  int prev_size = input_size_;
  for (size_t layer = 0; layer < hidden_sizes_.size(); ++layer) {
    layer_input_sizes_[layer] = prev_size;
    layer_output_sizes_[layer] = hidden_sizes_[layer];
    weights_[layer].assign(static_cast<size_t>(prev_size) * hidden_sizes_[layer],
                           0.0);
    biases_[layer].assign(hidden_sizes_[layer], 0.0);
    prev_size = hidden_sizes_[layer];
  }

  const size_t out_layer = hidden_sizes_.size();
  layer_input_sizes_[out_layer] = prev_size;
  layer_output_sizes_[out_layer] = output_size_;
  weights_[out_layer].assign(static_cast<size_t>(prev_size) * output_size_, 0.0);
  biases_[out_layer].assign(output_size_, 0.0);

  initialize_weights();
}

void MLP::initialize_weights() {
  // 使用 He 初始化（针对 ReLU 隐藏层）
  // 对于隐藏层（ReLU），采用标准差 sqrt(2 / fan_in)
  // 对于输出层（线性），采用更保守的 Xavier-like 初始化 sqrt(1 / fan_in)
  for (size_t layer = 0; layer < weights_.size(); ++layer) {
    const int fan_in = layer_input_sizes_[layer];
    const int fan_out = layer_output_sizes_[layer];
    auto &w = weights_[layer];

    // 防护：避免 fan_in 为 0（虽然正常网络不应出现）
    double std_dev = 0.01;
    if (fan_in > 0) {
      if (layer < weights_.size() - 1) {
        // 隐藏层（ReLU）使用 He 初始化
        std_dev = std::sqrt(2.0 / static_cast<double>(fan_in));
      } else {
        // 输出层（线性）使用较小方差的 Xavier-like 初始化
        std_dev = std::sqrt(1.0 / static_cast<double>(fan_in));
      }
    }

    std::normal_distribution<double> dist(0.0, std_dev);
    for (int j = 0; j < fan_out; ++j) {
      double *row = w.data() + static_cast<size_t>(j) * fan_in;
      for (int k = 0; k < fan_in; ++k) {
        row[k] = dist(rng_);
      }
    }
  }
}

double MLP::relu(double x) const {
  if (std::isnan(x) || std::isinf(x)) {
    std::cerr << "警告: ReLU输入包含NaN或Inf: " << x << std::endl;
    return 0.0;
  }
  return std::max(0.0, x);
}

double MLP::relu_derivative(double x) const {
  if (std::isnan(x) || std::isinf(x)) {
    std::cerr << "警告: ReLU导数输入包含NaN或Inf: " << x << std::endl;
    return 0.0;
  }
  return x > 0 ? 1.0 : 0.0;
}

double MLP::sigmoid(double x) const {
  if (std::isnan(x)) {
    std::cerr << "警告: Sigmoid输入包含NaN: " << x << std::endl;
    return 0.0;
  }
  if (x < -709) {
    return 0.0;
  } else if (x > 709) {
    return 1.0;
  }
  return 1.0 / (1.0 + std::exp(-x));
}

double MLP::sigmoid_derivative(double x) const {
  if (std::isnan(x)) {
    std::cerr << "警告: Sigmoid导数输入包含NaN: " << x << std::endl;
    return 0.0;
  }
  double s = sigmoid(x);
  return s * (1.0 - s);
}

double MLP::relu(double x) { return static_cast<const MLP *>(this)->relu(x); }
double MLP::relu_derivative(double x) {
  return static_cast<const MLP *>(this)->relu_derivative(x);
}
double MLP::sigmoid(double x) { return static_cast<const MLP *>(this)->sigmoid(x); }
double MLP::sigmoid_derivative(double x) {
  return static_cast<const MLP *>(this)->sigmoid_derivative(x);
}

void MLP::apply_dropout(std::vector<double> &activations) {
  if (dropout_rate_ <= 0.0 || dropout_rate_ >= 1.0) {
    return;
  }

  const double keep_prob = 1.0 - dropout_rate_;
  const double scale = 1.0 / keep_prob;

  for (double &value : activations) {
    double r = uniform_dist_(rng_);
    if (r < dropout_rate_) {
      value = 0.0;
    } else {
      value *= scale;
    }
  }
}

double MLP::mse_loss(const std::vector<double> &prediction,
                     const std::vector<double> &target) {
  if (prediction.size() != target.size()) {
    throw std::invalid_argument("预测和目标大小不匹配");
  }

  double sum = 0.0;
  for (size_t i = 0; i < prediction.size(); ++i) {
    double diff = prediction[i] - target[i];
    sum += diff * diff;
  }

  return sum / prediction.size();
}

std::vector<double>
MLP::mse_loss_derivative(const std::vector<double> &prediction,
                         const std::vector<double> &target) const {
  if (prediction.size() != target.size()) {
    throw std::invalid_argument("预测和目标大小不匹配");
  }

  std::vector<double> derivative(prediction.size());
  const double factor = 2.0 / prediction.size();

  for (size_t i = 0; i < prediction.size(); ++i) {
    derivative[i] = factor * (prediction[i] - target[i]);
  }

  return derivative;
}

std::vector<double> MLP::forward(const std::vector<double> &input) {
  if (input.size() != static_cast<std::size_t>(input_size_)) {
    throw std::invalid_argument("输入大小不匹配");
  }

  std::vector<double> current = input;
  std::vector<double> next;
  const size_t num_layers = weights_.size();

  for (size_t layer = 0; layer < num_layers; ++layer) {
    const int in = layer_input_sizes_[layer];
    const int out = layer_output_sizes_[layer];
    next.resize(out);
    const auto &bias = biases_[layer];
    const auto &weights = weights_[layer];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int neuron = 0; neuron < out; ++neuron) {
      const double *w_row = weights.data() + static_cast<size_t>(neuron) * in;
      double sum = bias[neuron];
      for (int k = 0; k < in; ++k) {
        sum += w_row[k] * current[k];
      }
      next[neuron] = (layer < num_layers - 1) ? relu(sum) : sum;
    }

    current.swap(next);
  }

  return current;
}

std::vector<double> MLP::predict(const std::vector<double> &input) {
  return forward(input);
}

void MLP::forward_with_cache_into(
    const std::vector<double> &input,
    std::vector<std::vector<double>> &activations,
    std::vector<std::vector<double>> &linear_sums) const {
  if (input.size() != static_cast<std::size_t>(input_size_)) {
    throw std::invalid_argument("输入大小不匹配");
  }

  const size_t num_layers = weights_.size();
  activations.resize(num_layers + 1);
  linear_sums.resize(num_layers);
  activations[0].assign(input.begin(), input.end());

  for (size_t layer = 0; layer < num_layers; ++layer) {
    const int in = layer_input_sizes_[layer];
    const int out = layer_output_sizes_[layer];
    std::vector<double> &z = linear_sums[layer];
    std::vector<double> &a = activations[layer + 1];
    z.resize(out);
    a.resize(out);

    const double *prev = activations[layer].data();
    const auto &weights = weights_[layer];
    const auto &bias = biases_[layer];
    const bool is_hidden = layer < num_layers - 1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(!omp_in_parallel())
#endif
    for (int neuron = 0; neuron < out; ++neuron) {
      const double *w_row = weights.data() + static_cast<size_t>(neuron) * in;
      double sum = bias[neuron];
      for (int k = 0; k < in; ++k) {
        sum += w_row[k] * prev[k];
      }
      z[neuron] = sum;
      a[neuron] = is_hidden ? relu(sum) : sum;
    }
  }
}

std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>>
MLP::forward_with_cache(const std::vector<double> &input) {
  std::vector<std::vector<double>> activations;
  std::vector<std::vector<double>> linear_sums;
  forward_with_cache_into(input, activations, linear_sums);
  return {std::move(activations), std::move(linear_sums)};
}

void MLP::compute_gradients_into(
    const std::vector<double> &target,
    const std::vector<std::vector<double>> &activations,
    const std::vector<std::vector<double>> &linear_sums,
    std::vector<std::vector<double>> &grad_w_out,
    std::vector<std::vector<double>> &grad_b_out) const {
  const size_t num_layers = weights_.size();
  if (activations.size() != num_layers + 1 || linear_sums.size() != num_layers) {
    throw std::invalid_argument("activations/linear_sums 尺寸不匹配");
  }

  std::vector<double> delta = mse_loss_derivative(activations.back(), target);

  for (int layer = static_cast<int>(num_layers) - 1; layer >= 0; --layer) {
    const int out = layer_output_sizes_[layer];
    const int in = layer_input_sizes_[layer];
    const bool is_hidden = layer < static_cast<int>(num_layers) - 1;
    const std::vector<double> &a_prev = activations[layer];
    std::vector<double> &grad_w_layer = grad_w_out[layer];
    std::vector<double> &grad_b_layer = grad_b_out[layer];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int neuron = 0; neuron < out; ++neuron) {
      double g = delta[neuron];
      if (is_hidden) {
        g *= relu_derivative(linear_sums[layer][neuron]);
      }
      grad_b_layer[neuron] = g;

      double *grad_row = grad_w_layer.data() + static_cast<size_t>(neuron) * in;
      const double *a_prev_ptr = a_prev.data();
      for (int k = 0; k < in; ++k) {
        grad_row[k] = g * a_prev_ptr[k];
      }
    }

    if (layer > 0) {
      std::vector<double> delta_prev(in, 0.0);
      const double *weight_ptr = weights_[layer].data();
      const std::vector<double> &grad_b_layer_const = grad_b_layer;
      const bool prev_is_hidden = (layer - 1) < static_cast<int>(num_layers) - 1;
      const std::vector<double> &prev_linear = linear_sums[layer - 1];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (int i = 0; i < in; ++i) {
        double sum = 0.0;
        for (int neuron = 0; neuron < out; ++neuron) {
          sum += weight_ptr[static_cast<size_t>(neuron) * in + i] *
                 grad_b_layer_const[neuron];
        }
        if (prev_is_hidden) {
          sum *= relu_derivative(prev_linear[i]);
        }
        delta_prev[i] = sum;
      }
      delta.swap(delta_prev);
    }
  }
}

void MLP::backward(const std::vector<double> &target,
                   const std::vector<std::vector<double>> &activations,
                   const std::vector<std::vector<double>> &linear_sums,
                   double learning_rate) {
  const size_t num_layers = weights_.size();
  std::vector<std::vector<double>> grad_w(num_layers);
  std::vector<std::vector<double>> grad_b(num_layers);
  for (size_t layer = 0; layer < num_layers; ++layer) {
    grad_w[layer].assign(static_cast<size_t>(layer_output_sizes_[layer]) *
                             layer_input_sizes_[layer],
                         0.0);
    grad_b[layer].assign(layer_output_sizes_[layer], 0.0);
  }

  compute_gradients_into(target, activations, linear_sums, grad_w, grad_b);

  for (size_t layer = 0; layer < num_layers; ++layer) {
    const int in = layer_input_sizes_[layer];
    const int out = layer_output_sizes_[layer];
    double *weight_ptr = weights_[layer].data();
    double *bias_ptr = biases_[layer].data();
    const double *grad_w_ptr = grad_w[layer].data();
    const double *grad_b_ptr = grad_b[layer].data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int neuron = 0; neuron < out; ++neuron) {
      const double gb = grad_b_ptr[neuron];
      bias_ptr[neuron] -= learning_rate * gb;

      double *w_row = weight_ptr + static_cast<size_t>(neuron) * in;
      const double *gw_row = grad_w_ptr + static_cast<size_t>(neuron) * in;
      for (int k = 0; k < in; ++k) {
        w_row[k] -= learning_rate * gw_row[k];
      }
    }
  }
}

void MLP::train(const std::vector<std::vector<double>> &inputs,
                const std::vector<std::vector<double>> &targets,
                double learning_rate, int batch_size) {
  if (inputs.size() != targets.size()) {
    throw std::invalid_argument("训练数据和目标数量不匹配");
  }

  const size_t n = inputs.size();
  if (n == 0) return;
  if (batch_size <= 0) batch_size = 1;

  std::vector<size_t> indices(n);
  for (size_t i = 0; i < n; ++i) indices[i] = i;
  std::shuffle(indices.begin(), indices.end(), rng_);

  const size_t num_layers = weights_.size();
  const double grad_clip = 5.0;
  double total_loss = 0.0;

  size_t processed = 0;
  while (processed < n) {
    const size_t end = std::min(processed + static_cast<size_t>(batch_size), n);

    std::vector<std::vector<double>> grad_w(num_layers);
    std::vector<std::vector<double>> grad_b(num_layers);
    for (size_t layer = 0; layer < num_layers; ++layer) {
      grad_w[layer].assign(static_cast<size_t>(layer_output_sizes_[layer]) *
                               layer_input_sizes_[layer],
                           0.0);
      grad_b[layer].assign(layer_output_sizes_[layer], 0.0);
    }

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    std::vector<std::vector<std::vector<double>>> thread_grad_w(num_threads);
    std::vector<std::vector<std::vector<double>>> thread_grad_b(num_threads);
    for (int t = 0; t < num_threads; ++t) {
      thread_grad_w[t].resize(num_layers);
      thread_grad_b[t].resize(num_layers);
      for (size_t layer = 0; layer < num_layers; ++layer) {
        thread_grad_w[t][layer].assign(
            static_cast<size_t>(layer_output_sizes_[layer]) *
                layer_input_sizes_[layer],
            0.0);
        thread_grad_b[t][layer].assign(layer_output_sizes_[layer], 0.0);
      }
    }

    std::vector<double> thread_loss(num_threads, 0.0);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif

      auto &local_grad_w = thread_grad_w[tid];
      auto &local_grad_b = thread_grad_b[tid];
      double local_loss = 0.0;

      std::vector<std::vector<double>> activations(num_layers + 1);
      std::vector<std::vector<double>> linear_sums(num_layers);
      std::vector<std::vector<double>> sample_grad_w(num_layers);
      std::vector<std::vector<double>> sample_grad_b(num_layers);
      for (size_t layer = 0; layer < num_layers; ++layer) {
        sample_grad_w[layer].assign(
            static_cast<size_t>(layer_output_sizes_[layer]) *
                layer_input_sizes_[layer],
            0.0);
        sample_grad_b[layer].assign(layer_output_sizes_[layer], 0.0);
      }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t idx = processed; idx < end; ++idx) {
        const size_t sample_idx = indices[idx];
        forward_with_cache_into(inputs[sample_idx], activations, linear_sums);
        const std::vector<double> &pred = activations.back();
        local_loss += mse_loss(pred, targets[sample_idx]);

        for (size_t layer = 0; layer < num_layers; ++layer) {
          std::fill(sample_grad_w[layer].begin(), sample_grad_w[layer].end(),
                    0.0);
          std::fill(sample_grad_b[layer].begin(), sample_grad_b[layer].end(),
                    0.0);
        }

        compute_gradients_into(targets[sample_idx], activations, linear_sums,
                               sample_grad_w, sample_grad_b);

        for (size_t layer = 0; layer < num_layers; ++layer) {
          const int out = layer_output_sizes_[layer];
          const int in = layer_input_sizes_[layer];
          double *local_b = local_grad_b[layer].data();
          double *local_w = local_grad_w[layer].data();
          const double *sample_b = sample_grad_b[layer].data();
          const double *sample_w = sample_grad_w[layer].data();

          for (int neuron = 0; neuron < out; ++neuron) {
            double g_b = sample_b[neuron];
            if (g_b > grad_clip) g_b = grad_clip;
            if (g_b < -grad_clip) g_b = -grad_clip;
            local_b[neuron] += g_b;

            double *local_row = local_w + static_cast<size_t>(neuron) * in;
            const double *sample_row = sample_w + static_cast<size_t>(neuron) * in;
            for (int k = 0; k < in; ++k) {
              double g_w = sample_row[k];
              if (g_w > grad_clip) g_w = grad_clip;
              if (g_w < -grad_clip) g_w = -grad_clip;
              local_row[k] += g_w;
            }
          }
        }
      }

      thread_loss[tid] = local_loss;
    }

    for (int t = 0; t < num_threads; ++t) {
      for (size_t layer = 0; layer < num_layers; ++layer) {
        double *grad_b_layer = grad_b[layer].data();
        double *grad_w_layer = grad_w[layer].data();
        const double *thread_b = thread_grad_b[t][layer].data();
        const double *thread_w = thread_grad_w[t][layer].data();
        for (size_t idx2 = 0; idx2 < grad_b[layer].size(); ++idx2) {
          grad_b_layer[idx2] += thread_b[idx2];
        }
        for (size_t idx2 = 0; idx2 < grad_w[layer].size(); ++idx2) {
          grad_w_layer[idx2] += thread_w[idx2];
        }
      }
    }

    for (int t = 0; t < num_threads; ++t) {
      total_loss += thread_loss[t];
    }

    const double inv_batch = 1.0 / static_cast<double>(end - processed);
    for (size_t layer = 0; layer < num_layers; ++layer) {
      const int in = layer_input_sizes_[layer];
      const int out = layer_output_sizes_[layer];
      double *weight_ptr = weights_[layer].data();
      double *bias_ptr = biases_[layer].data();
      const double *grad_w_ptr = grad_w[layer].data();
      const double *grad_b_ptr = grad_b[layer].data();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (int neuron = 0; neuron < out; ++neuron) {
        double db = grad_b_ptr[neuron] * inv_batch;
        if (std::isfinite(db)) {
          bias_ptr[neuron] -= learning_rate * db;
        }

        double *w_row = weight_ptr + static_cast<size_t>(neuron) * in;
        const double *gw_row = grad_w_ptr + static_cast<size_t>(neuron) * in;
        for (int k = 0; k < in; ++k) {
          double dw = gw_row[k] * inv_batch;
          if (std::isfinite(dw)) {
            w_row[k] -= learning_rate * dw;
          }
        }
      }
    }

    processed = end;
  }

  const double avg_loss = total_loss / static_cast<double>(n);
  std::cout << "训练阶段完成 - 平均损失: " << std::fixed << std::setprecision(6)
            << avg_loss << std::endl;
}

double MLP::evaluate(const std::vector<std::vector<double>> &inputs,
                     const std::vector<std::vector<double>> &targets) {
  if (inputs.size() != targets.size()) {
    throw std::invalid_argument("输入和目标数量不匹配");
  }

  double total_loss = 0.0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    total_loss += mse_loss(forward(inputs[i]), targets[i]);
  }

  return total_loss / inputs.size();
}

void MLP::save_model(const std::string &filename) {
  std::ofstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("无法打开文件进行保存: " + filename);
  }

  file << input_size_ << " " << hidden_sizes_.size() << " " << output_size_
       << " " << dropout_rate_ << std::endl;
  for (int size : hidden_sizes_) {
    file << size << " ";
  }
  file << std::endl;

  for (size_t layer = 0; layer < weights_.size(); ++layer) {
    const int in = layer_input_sizes_[layer];
    const int out = layer_output_sizes_[layer];
    const auto &weights = weights_[layer];
    const auto &biases = biases_[layer];
    for (int neuron = 0; neuron < out; ++neuron) {
      const double *row = weights.data() + static_cast<size_t>(neuron) * in;
      for (int k = 0; k < in; ++k) {
        file << row[k] << " ";
      }
      file << biases[neuron] << " ";
    }
    file << std::endl;
  }

  file.close();
  std::cout << "模型已保存到: " << filename << std::endl;
}

void MLP::load_model(const std::string &filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("无法打开文件进行加载: " + filename);
  }

  int hidden_layers_count;
  file >> input_size_ >> hidden_layers_count >> output_size_ >> dropout_rate_;

  hidden_sizes_.resize(hidden_layers_count);
  for (int i = 0; i < hidden_layers_count; ++i) {
    file >> hidden_sizes_[i];
  }

  const size_t num_layers = hidden_sizes_.size() + 1;
  weights_.resize(num_layers);
  biases_.resize(num_layers);
  layer_input_sizes_.resize(num_layers);
  layer_output_sizes_.resize(num_layers);

  int prev_size = input_size_;
  for (size_t layer = 0; layer < hidden_sizes_.size(); ++layer) {
    const int out = hidden_sizes_[layer];
    layer_input_sizes_[layer] = prev_size;
    layer_output_sizes_[layer] = out;
    weights_[layer].assign(static_cast<size_t>(prev_size) * out, 0.0);
    biases_[layer].assign(out, 0.0);
    for (int neuron = 0; neuron < out; ++neuron) {
      double *row = weights_[layer].data() + static_cast<size_t>(neuron) * prev_size;
      for (int k = 0; k < prev_size; ++k) {
        file >> row[k];
      }
      file >> biases_[layer][neuron];
    }
    prev_size = out;
  }

  const size_t last_layer = hidden_sizes_.size();
  layer_input_sizes_[last_layer] = prev_size;
  layer_output_sizes_[last_layer] = output_size_;
  weights_[last_layer].assign(static_cast<size_t>(prev_size) * output_size_, 0.0);
  biases_[last_layer].assign(output_size_, 0.0);
  for (int neuron = 0; neuron < output_size_; ++neuron) {
    double *row = weights_[last_layer].data() + static_cast<size_t>(neuron) * prev_size;
    for (int k = 0; k < prev_size; ++k) {
      file >> row[k];
    }
    file >> biases_[last_layer][neuron];
  }

  file.close();
  std::cout << "模型已从文件加载: " << filename << std::endl;
}

int MLP::get_parameter_count() const {
  int count = 0;
  for (size_t layer = 0; layer < weights_.size(); ++layer) {
    count += layer_output_sizes_[layer] * (layer_input_sizes_[layer] + 1);
  }
  return count;
}

void MLP::print_architecture() const {
  std::cout << "MLP网络架构:" << std::endl;
  std::cout << "输入层: " << input_size_ << " 个神经元" << std::endl;

  for (size_t i = 0; i < hidden_sizes_.size(); ++i) {
    std::cout << "隐藏层 " << (i + 1) << ": " << hidden_sizes_[i]
              << " 个神经元" << std::endl;
  }

  std::cout << "输出层: " << output_size_ << " 个神经元" << std::endl;
  std::cout << "总参数数量: " << get_parameter_count() << std::endl;
}
