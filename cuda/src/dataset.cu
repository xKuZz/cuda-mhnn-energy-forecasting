#include "dataset.cuh"


void Dataset::readData(std::vector<std::vector<float>>& data)
{
    // Processed dataset files store one time series per line. In the paper
    // experiments, row 0 is consumption and row 1 is temperature.
    std::ifstream file(path.c_str());
    std::string line;
    float aux;

    while (std::getline(file, line)) {
        std::stringstream linesplitter(line);
        data.push_back({});
        while (linesplitter >> aux) {
            data[data.size() - 1].push_back(aux);
        }
    }
}

Dataset::Dataset(const std::string& path, int lags, int n_features_in, int output_size)
{
    this->path = path;
    this->lags = lags;
    this->n_features_in = n_features_in;
    this->output_size = output_size;
    
}

Dataset::~Dataset()
{
    //CUDA_CALL(cudaFree(d_x));
    //CUDA_CALL(cudaFree(d_y));
    //CUDA_CALL(cudaFree(d_test_x));
    //CUDA_CALL(cudaFree(d_test_y));
}


void Dataset::prepareMLP()
{
    if (prepared) return;
    prepared = true;
    std::vector<std::vector<float>> data;
    readData(data);

    std::vector<float> x;
    std::vector<float> y;

    int total_n_samples = (data[0].size() - lags) / output_size;
    true_n_samples = total_n_samples * 0.7;
    true_n_samples_test = total_n_samples - true_n_samples;

    // Fit each scaler only on the chronological training block to avoid using
    // information from the test partition during normalization.
    for (int i = 0; i < data.size(); ++i) {
        scalers.emplace_back();
        std::vector<float> data_f(data[i].begin(), data[i].begin() + true_n_samples * output_size+lags);
        scalers[i].fit(data_f);
        scalers[i].transform(data[i]);
    }

    int input_size = lags * n_features_in;
    padded_input_size = ((input_size % 8) == 0) ? input_size : (input_size + 8 - (input_size % 8));

    prepareMLPPartition(data, d_x, d_y, true_n_samples, n_samples);
    prepareMLPPartition(data, d_test_x, d_test_y, true_n_samples_test, n_samples_test, true_n_samples);
}

void Dataset::prepareMLPPartition(const std::vector<std::vector<float>>& data, float*& _d_x, float*& _d_y, int _true_n_samples, int& _n_samples, int start)
{
    std::vector<float> x;
    std::vector<float> y;
    int input_size = lags * n_features_in;
    _n_samples = ((_true_n_samples % 8) == 0) ? _true_n_samples : (_true_n_samples + 8 - (_true_n_samples % 8));
    // MLP inputs are laid out by lag, feature and sample. Sample and input
    // padding keep dimensions aligned with the CUDA matrix kernels.
    for (int j = 0; j < lags; j++) {
        for (int f = 0; f < n_features_in; f++) {
            for (int i = 0; i < _true_n_samples; i++) {
                x.push_back(data[f][(start + i) * output_size + j]);
            }
            for (int i = _true_n_samples; i < _n_samples; i++) {
                x.push_back(0.0);
            }
        }
    }
    for (int j = 0; j < padded_input_size - input_size; ++j) {
        for (int i = 0; i < _n_samples; i++) {
            x.push_back(0.0);
        }
    }

    // The forecast target is always the consumption series.
    for (int j = 0; j < output_size; j++) {
        for (int i = 0; i < _true_n_samples; i++) {
            y.push_back(data[0][lags + (start + i) * output_size + j]);
        }
    }

    CUDA_CALL(cudaMalloc((void**)&_d_x, _n_samples * padded_input_size * sizeof(float)));
    CUDA_CALL(cudaMalloc((void**)&_d_y, _true_n_samples * output_size * sizeof(float)));

    CUDA_CALL(cudaMemcpy(_d_x, (void*)x.data(), _n_samples * padded_input_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(_d_y, (void*)y.data(), _true_n_samples * output_size * sizeof(float), cudaMemcpyHostToDevice));

}

void Dataset::prepareRecurrentPartition(const std::vector<std::vector<float>>& data, float*& _d_x, float*& _d_y, int _true_n_samples, int& _n_samples, int start)
{
    std::vector<float> x;
    std::vector<float> y;

    int input_size = n_features_in;
    _n_samples = ((_true_n_samples % 8) == 0) ? _true_n_samples : (_true_n_samples + 8 - (_true_n_samples % 8));

    // Recurrent inputs keep each time step grouped before moving to the next
    // lag, matching the memory layout expected by the Elman and LSTM kernels.
    for (int j = 0; j < lags; j++) {
        for (int f = 0; f < n_features_in; f++) {
            for (int i = 0; i < _true_n_samples; i++) {
                x.push_back(data[f][(start + i) * output_size + j]);
            }
            for (int i = _true_n_samples; i < _n_samples; i++) {
                x.push_back(0.0);
            }
        }
        for (int f = 0; f < padded_input_size - input_size; ++f) {
            for (int i = 0; i < _n_samples; i++) {
                x.push_back(0.0);
            }
        }
    }

    for (int j = 0; j < output_size; j++) {
        for (int i = 0; i < _true_n_samples; i++) {
            y.push_back(data[0][lags + (start + i) * output_size + j]);
        }
    }

    CUDA_CALL(cudaMalloc((void**)&_d_x, _n_samples * lags * padded_input_size * sizeof(float)));
    CUDA_CALL(cudaMalloc((void**)&_d_y, _true_n_samples * lags * output_size * sizeof(float)));

    CUDA_CALL(cudaMemcpy(_d_x, (void*)x.data(), _n_samples * lags * padded_input_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(_d_y, (void*)y.data(), _true_n_samples * output_size * sizeof(float), cudaMemcpyHostToDevice));

}

void Dataset::prepareRecurrent()
{
    if (prepared) return;
    prepared = true;
    std::vector<std::vector<float>> data;
    readData(data);

    std::vector<float> x;
    std::vector<float> y;

    int total_n_samples = (data[0].size() - lags) / output_size;
    true_n_samples = total_n_samples * 0.7;
    true_n_samples_test = total_n_samples - true_n_samples;

    // Recurrent models use the same chronological split and train-only scaling
    // as the MLP path.
    for (int i = 0; i < data.size(); ++i) {
        scalers.emplace_back();
        std::vector<float> data_f(data[i].begin(), data[i].begin() + output_size * true_n_samples);
        scalers[i].fit(data_f);
        scalers[i].transform(data[i]);
    }

    padded_input_size = ((n_features_in % 8) == 0) ? n_features_in : (n_features_in + 8 - (n_features_in % 8));

    prepareRecurrentPartition(data, d_x, d_y, true_n_samples, n_samples);
    prepareRecurrentPartition(data, d_test_x, d_test_y, true_n_samples_test, n_samples_test, true_n_samples);
}

float* Dataset::get_X()
{
    return d_x;
}

float* Dataset::get_Y()
{
    return d_y;
}

float* Dataset::get_X_test()
{
    return d_test_x;
}

float* Dataset::get_Y_test()
{
    return d_test_y;
}

void Dataset::unscale_for_fitness(float* preds_pointer, int h_preds_size)
{
    // Test metrics are computed in the original consumption scale, so only the
    // consumption scaler is inverted for predictions and targets.
    std::vector<float> h_preds(h_preds_size);
    std::vector<float> y(true_n_samples_test * output_size);

    CUDA_CALL(cudaMemcpy(h_preds.data(), preds_pointer, h_preds_size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(y.data(), d_test_y, true_n_samples_test * output_size * sizeof(float), cudaMemcpyDeviceToHost));

    scalers[0].inverse_transform(h_preds);
    scalers[0].inverse_transform(y);

    CUDA_CALL(cudaMemcpy(preds_pointer, h_preds.data(), h_preds_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(d_test_y, y.data(), true_n_samples_test * output_size * sizeof(float), cudaMemcpyHostToDevice));

}

int Dataset::getPaddedNSamples()
{
    return n_samples;
}

int Dataset::getActualNSamples()
{
    return true_n_samples;
}

int Dataset::getPaddedNSamplesTest()
{
    return n_samples_test;
}

int Dataset::getActualNSamplesTest()
{
    return true_n_samples_test;
}

int Dataset::getLags()
{
    return lags;
}

int Dataset::getNFeaturesIn()
{
    return n_features_in;
}

int Dataset::getOutputSize()
{
    return output_size;
}

int Dataset::getPaddedInputSize()
{
    return padded_input_size;
}
