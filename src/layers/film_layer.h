#ifndef FILM_LAYER_H
#define FILM_LAYER_H

#include <torch/torch.h>

namespace camera_aware_depth {

/**
 * @brief Feature-wise Linear Modulation (FiLM) layer
 *
 * Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", AAAI 2018.
 *
 *   FiLM(F; gamma, beta) = gamma * F + beta
 *
 * F is a feature map (B, C, H, W); gamma and beta (B, C) are predicted from the
 * camera vector by a small MLP and broadcast over the spatial dimensions.
 *
 * The MLP has no batch normalisation. The modulation of one image must depend
 * only on the camera of that image: with batch statistics it also depends on
 * which other cameras are in the batch, and the output changes with the batch
 * size. The heads start at gamma = 1, beta = 0, so the layer is the identity
 * at initialisation.
 */
struct FiLMLayerImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr};
    torch::nn::Linear fc2{nullptr};
    torch::nn::Linear fc_gamma{nullptr};
    torch::nn::Linear fc_beta{nullptr};

    int feature_channels_;

    /// With `record` set, gamma and beta of the last forward pass are kept for visualisation
    bool record = false;
    torch::Tensor last_gamma, last_beta;

    /**
     * @param camera_dim Dimension of the camera vector
     * @param feature_channels Number of feature channels to modulate
     * @param hidden_dim Width of the second MLP layer
     */
    FiLMLayerImpl(int camera_dim, int feature_channels, int hidden_dim = 256)
        : feature_channels_(feature_channels) {
        fc1 = register_module("fc1", torch::nn::Linear(camera_dim, 128));
        fc2 = register_module("fc2", torch::nn::Linear(128, hidden_dim));
        fc_gamma = register_module("fc_gamma", torch::nn::Linear(hidden_dim, feature_channels));
        fc_beta = register_module("fc_beta", torch::nn::Linear(hidden_dim, feature_channels));

        torch::nn::init::normal_(fc_gamma->weight, 0.0, 0.01);
        torch::nn::init::constant_(fc_gamma->bias, 1.0);
        torch::nn::init::normal_(fc_beta->weight, 0.0, 0.01);
        torch::nn::init::constant_(fc_beta->bias, 0.0);
    }

    /// gamma and beta, each (B, C), for camera vectors (B, camera_dim)
    std::pair<torch::Tensor, torch::Tensor> get_modulation_params(torch::Tensor camera_params) {
        auto h = torch::relu(fc1(camera_params));
        h = torch::relu(fc2(h));
        return std::make_pair(fc_gamma(h), fc_beta(h));
    }

    /**
     * @param features Feature map (B, C, H, W)
     * @param camera_params Camera vectors (B, camera_dim)
     * @return Modulated features (B, C, H, W)
     */
    torch::Tensor forward(torch::Tensor features, torch::Tensor camera_params) {
        auto [gamma, beta] = get_modulation_params(camera_params);
        if (record) {
            last_gamma = gamma.detach();
            last_beta = beta.detach();
        }
        return gamma.unsqueeze(-1).unsqueeze(-1) * features + beta.unsqueeze(-1).unsqueeze(-1);
    }
};
TORCH_MODULE(FiLMLayer);

} // namespace camera_aware_depth

#endif // FILM_LAYER_H
