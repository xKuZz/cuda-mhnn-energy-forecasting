#include "nn.cuh"
#include "metaheuristic_commons.cuh"
#include <random>
#include <chrono>
using namespace std::chrono;

class PoliticalOptimizer
{
private:
	int n;
	int base_seed;

	float lambda_start;
	float lambda;

	float* d_population;
	float* d_prev_population;
	float* d_aux_population;

	float* d_population_clone_leaders;
	float* d_fitness_clone_leaders;

	float* d_fitness;
	float* d_prev_fitness;
	float* d_aux_fitness;

	int* d_party_leaders_idx;
	int* d_constituency_winners_idx;

	float* d_party_leaders;
	float* d_constituency_winners;

	float* d_party_leaders_fitness;
	float* d_constituency_winners_fitness;

	int* d_parl_to_winners;

	int* d_ps_min_fitness_idx;
	curandState* d_states;

	NN* my_nn;
	NN* my_nn2;

	int individual_size;
	int population_size;
	int n_blocks;
	int n_blocks_ps;
	int block_size = 1024;
	std::chrono::time_point<std::chrono::high_resolution_clock> start_clock;
	void party_switching(float rate, std::mt19937& hgen, std::uniform_real_distribution<float>& dis, std::uniform_int_distribution<int>& dis_int);
public:
	
	PoliticalOptimizer(NN* my_nn, int n = 10, float lambda_start = 1.0, int base_seed=1996);
	float run(int n_evaluations);
	float run_memetic(int n_evaluations, float memetic_perc=0.1);
};

