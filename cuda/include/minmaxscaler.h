#pragma once
#include <algorithm>
#include <vector>
class MinMaxScaler
{
private:
	bool fitted = false;
	float lower_bound = 0;
	float upper_bound = 1;

	float data_min, data_max;

public:
	MinMaxScaler(float lower_bound = 0, float upper_bound = 1);
	void fit(const std::vector<float>& data);


	void transform(std::vector<float>& data) const;

	void inverse_transform(std::vector<float>& data) const;

	bool isFitted() const;
};

