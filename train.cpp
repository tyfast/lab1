#include "mlp.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <sstream>
#include <string>
#include <vector>

void print_training_progress(int epoch, int total_epochs, double train_loss,
                             double val_loss) {
  std::cout << "--------------------------" << std::endl;
  std::cout << "Epoch " << std::setw(3) << epoch + 1 << "/" << total_epochs
            << " - 训练损失: " << std::fixed << std::setprecision(6)
            << train_loss << " - 验证损失: " << std::fixed
            << std::setprecision(6) << val_loss << std::endl;
}

void save_training_history(const std::vector<double> &train_losses,
                           const std::vector<double> &val_losses,
                           const std::string &filename) {
  std::ofstream file(filename);
  if (!file.is_open()) {
    std::cerr << "无法创建训练历史文件: " << filename << std::endl;
    return;
  }

  file << "epoch,train_loss,val_loss" << std::endl;
  for (size_t i = 0; i < train_losses.size(); ++i) {
    file << (i + 1) << "," << train_losses[i] << "," << val_losses[i]
         << std::endl;
  }

  file.close();
  std::cout << "训练历史已保存到: " << filename << std::endl;
}

// 训练流程：默认运行多轮训练并在验证集上跟踪最佳模型（自动保存 best_model.txt）
int main() {
  std::cout << "=== MLP网络训练程序 ===" << std::endl;
  std::cout << "用于预测两个输入数字的乘积" << std::endl;
  std::cout << "========================================" << std::endl;

  std::vector<std::vector<double>> train_inputs, train_targets;
  std::vector<std::vector<double>> val_inputs, val_targets;

  const int train_size = 8000;
  const int val_size = 2000;

  // 尝试读取已存在的数据文件
  bool data_loaded = false;

  // 检查训练数据文件是否存在（支持在项目根或 build/ 下运行二进制）
  std::string train_path = "train_data.csv";
  std::string val_path = "val_data.csv";
  std::ifstream train_file_check(train_path);
  std::ifstream val_file_check(val_path);

  // 如果当前目录没有数据文件，尝试上一级目录（常见于在 build/ 下运行可执行文件）
  if (!(train_file_check.good() && val_file_check.good())) {
    train_file_check.close();
    val_file_check.close();
    train_path = "../train_data.csv";
    val_path = "../val_data.csv";
    train_file_check.open(train_path);
    val_file_check.open(val_path);
  }

  if (train_file_check.good() && val_file_check.good()) {
    std::cout << "发现已存在的数据文件，正在加载..." << std::endl;

    // 加载训练数据
    train_file_check.close();
    std::ifstream train_file(train_path);
    std::string line;
    std::getline(train_file, line); // 跳过标题行

    while (std::getline(train_file, line) && train_inputs.size() < train_size) {
      std::istringstream ss(line);
      std::string cell;
      std::vector<double> input(2);
      std::vector<double> target(1);

      std::getline(ss, cell, ',');
      input[0] = std::stod(cell);
      std::getline(ss, cell, ',');
      input[1] = std::stod(cell);
      std::getline(ss, cell, ',');
      target[0] = std::stod(cell);

      train_inputs.push_back(input);
      train_targets.push_back(target);
    }
    train_file.close();

    // 加载验证数据
  val_file_check.close();
  std::ifstream val_file(val_path);
    std::getline(val_file, line);

    while (std::getline(val_file, line) && val_inputs.size() < val_size) {
      std::istringstream ss(line);
      std::string cell;
      std::vector<double> input(2);
      std::vector<double> target(1);

      std::getline(ss, cell, ',');
      input[0] = std::stod(cell);
      std::getline(ss, cell, ',');
      input[1] = std::stod(cell);
      std::getline(ss, cell, ',');
      target[0] = std::stod(cell);

      val_inputs.push_back(input);
      val_targets.push_back(target);
    }
    val_file.close();

    if (train_inputs.size() == train_size && val_inputs.size() == val_size) {
      data_loaded = true;
      std::cout << "数据加载成功！" << std::endl;
      std::cout << "训练集大小: " << train_inputs.size() << std::endl;
      std::cout << "验证集大小: " << val_inputs.size() << std::endl;
    } else {
      std::cout << "数据集文件不完整，程序退出。" << std::endl;
      return 1;
    }
  }

  if (!data_loaded) {
    std::cout << "数据集文件不存在，程序退出。" << std::endl;
    return 1;
  }

  // 创建一个合理的默认网络结构（可根据需要调整）
  // 这里使用三层隐藏层作为默认示例：64, 32, 16
  std::vector<int> hidden_sizes = {64, 32, 16};
  // dropout 取 0.1 作为常用默认值
  MLP model(2, hidden_sizes, 1, 0.1);

  model.print_architecture();
  std::cout << std::endl;

  // 训练参数（可根据需要调整）
  const int epochs = 500;
  double learning_rate = 0.001;
  const int batch_size = 64;
  // 可配置项：评估频率与保存策略
  const int eval_every = 5; // 每 eval_every 个 epoch 做一次验证/打印/保存
  int improvement_count = 0; // 记录验证损失改善的次数
  const int save_every_improvements = 10; // 每多少次改善保存一次模型（例如10 -> 第1、11、21...次）

  // 记录训练历史
  std::vector<double> train_losses, val_losses;
  double best_val_loss = std::numeric_limits<double>::infinity();
  int best_epoch = -1;
  // 早停与学习率衰减参数
  int epochs_no_improve = 0;
  const int patience = 25; // 如果验证损失连续 patience 个 epoch 没有改善，则早停
  const int lr_patience = 10; // 学习率衰减的耐心值
  const double lr_factor = 0.2; // 学习率衰减因子

  auto start_time = std::chrono::high_resolution_clock::now();

  for (int epoch = 0; epoch < epochs; ++epoch) {
    model.train(train_inputs, train_targets, learning_rate, batch_size);

    // 评估与打印仅在每 eval_every 个 epoch 或最后一个 epoch 时执行
    if (epoch % eval_every == 0 || epoch == epochs - 1) {
      // 计算损失
      double train_loss = model.evaluate(train_inputs, train_targets);
      double val_loss = model.evaluate(val_inputs, val_targets);

      train_losses.push_back(train_loss);
      val_losses.push_back(val_loss);

      // 打印进度
      print_training_progress(epoch, epochs, train_loss, val_loss);

      if (val_loss < best_val_loss) {
        best_val_loss = val_loss;
        best_epoch = epoch;
        epochs_no_improve = 0; // 重置未改善计数
        improvement_count++;
        // 仅在第 1、(1+save_every_improvements)、... 次改善时保存模型
        if ((improvement_count - 1) % save_every_improvements == 0) {
          model.save_model("best_model.txt");
          std::cout << "✓ 保存最佳模型，验证损失: " << std::fixed
                    << std::setprecision(6) << val_loss << std::endl;
        } else {
          std::cout << "验证损失改善（第 " << improvement_count << " 次），但未保存模型（按 save_every_improvements 策略）" << std::endl;
        }
      } else {
        // 验证损失未改善
        epochs_no_improve++;

        // 学习率衰减逻辑：当未改善的 epoch 数达到 lr_patience 的倍数时衰减
        if (epochs_no_improve > 0 && (epochs_no_improve % lr_patience) == 0) {
          learning_rate *= lr_factor;
          std::cout << "学习率衰减! 新的学习率: " << std::scientific
                    << std::setprecision(6) << learning_rate << std::endl;
        }

        // 早停判断
        if (epochs_no_improve >= patience) {
          std::cout << "早停触发: 验证损失已在 " << patience
                    << " 个 epoch 内无改善，提前停止训练。" << std::endl;
          break;
        }
      }
    } // end eval_every block
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::seconds>(end_time - start_time);

  std::cout << "----------------------------------------" << std::endl;
  std::cout << "训练完成！" << std::endl;
  std::cout << "总用时: " << duration.count() << " 秒" << std::endl;
  std::cout << "最终训练损失: " << std::fixed << std::setprecision(6)
            << train_losses.back() << std::endl;
  std::cout << "最终验证损失: " << std::fixed << std::setprecision(6)
            << val_losses.back() << std::endl;
  if (best_epoch >= 0) {
    std::cout << "最佳验证损失: " << std::fixed << std::setprecision(6)
              << best_val_loss << " (epoch " << (best_epoch + 1) << ")" << std::endl;
  }

  // 保存训练历史（先备份旧文件）
  const std::string history_file = "training_history.csv";
  const std::string history_backup = "training_history_prev.csv";
  std::ifstream history_check(history_file);
  if (history_check.good()) {
    history_check.close();

    std::ifstream backup_check(history_backup);
    if (backup_check.good()) {
      backup_check.close();
      if (std::remove(history_backup.c_str()) != 0) {
        std::cerr << "警告: 无法删除旧的训练历史备份: "
                  << std::strerror(errno) << std::endl;
      }
    }

    if (std::rename(history_file.c_str(), history_backup.c_str()) == 0) {
      std::cout << "已备份上一轮训练历史: " << history_backup << std::endl;
    } else {
      std::cerr << "警告: 备份训练历史失败: " << std::strerror(errno)
                << std::endl;
    }
  }
  save_training_history(train_losses, val_losses, history_file);

  std::cout << "\n模型已保存为: best_model.txt" << std::endl;
  std::cout << "训练历史已保存为: training_history.csv" << std::endl;
  std::cout << "可以使用 validate.cpp 进行验证测试。" << std::endl;

  return 0;
}
