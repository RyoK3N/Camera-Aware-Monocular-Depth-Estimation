/**
 * @file test_tensorboard_logger.cpp
 * @brief Round-trip test for TensorBoardLoggerV2: every command type the trainer
 *        uses is sent through the pipe and must appear in the event file.
 *
 * Usage (from the repository root, needs python with torch + tensorboard):
 *   ./build/test_tensorboard_logger <log_dir>
 * Then inspect <log_dir> with TensorBoard or the EventAccumulator API.
 */
#include <iostream>
#include <map>
#include <string>

#include <torch/torch.h>

#include "../src/training/tensorboard_logger_v2.h"

using namespace camera_aware_depth;

int main(int argc, char* argv[]) {
    std::string log_dir = argc > 1 ? argv[1] : "./runs/logger_test";
    {
        TensorBoardLoggerV2 logger(log_dir);
        for (int step = 0; step < 5; ++step) {
            logger.addScalar("test/scalar", 1.0f / (step + 1), step);
        }
        // Known pattern: red increases left to right, green top to bottom, blue is zero
        auto image = torch::zeros({3, 48, 64});
        image[0] = torch::linspace(0, 1, 64).view({1, 64}).expand({48, 64});
        image[1] = torch::linspace(0, 1, 48).view({48, 1}).expand({48, 64});
        logger.addImage("test/image", image, 0);
        logger.addHistogram("test/histogram", torch::randn({1000}), 0);
        logger.addText("test/text", "logger round trip", 0);
        logger.addHParams({{"learning_rate", 2e-4f}, {"batch_size", 16.0f}}, {{"metric/abs_rel", 0.5f}});
        logger.flush();
    }  // destructor sends the shutdown command and waits for the writer
    std::cout << "\nLogger test finished, events written to " << log_dir << std::endl;
    return 0;
}
