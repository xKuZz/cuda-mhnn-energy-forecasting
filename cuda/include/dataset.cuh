#pragma once
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

#include "minmaxscaler.h"
#include "nn.cuh"
class Dataset
{

private:
	std::string path;
	float* d_x;
	float* d_y;

	float* d_test_x;
	float* d_test_y;

	int n_samples;
	int true_n_samples;
	int n_samples_test;
	int true_n_samples_test;
	int lags;
	int n_features_in;
	int output_size;
	int padded_input_size;

	void readData(std::vector<std::vector<float>>& data);
	std::vector<MinMaxScaler> scalers;
	bool prepared = false;
	

public:
	Dataset() {

	}
	Dataset(const std::string& path, int lags, int n_features_in, int output_size);
	~Dataset();
	void prepareMLP();
	void prepareMLPPartition(const std::vector<std::vector<float>>& data, float*& _d_x, float*& _d_y, int n_samples, int& padded_n_samples, int start = 0);
	void prepareRecurrentPartition(const std::vector<std::vector<float>>& data, float*& _d_x, float*& _d_y, int n_samples, int& padded_n_samples, int start = 0);
	void prepareRecurrent();
	float* get_X();
	float* get_Y();
	float* get_X_test();
	float* get_Y_test();

	void unscale_for_fitness(float* preds_pointer, int h_preds_size);
	int getPaddedNSamples();
	int getActualNSamples();

	int getPaddedNSamplesTest();
	int getActualNSamplesTest();

	int getLags();
	int getNFeaturesIn();
	int getOutputSize();
	int getPaddedInputSize();

};

