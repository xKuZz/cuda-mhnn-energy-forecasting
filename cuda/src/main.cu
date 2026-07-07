
#include "cublas_v2.h"
#include "curand.h"
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <algorithm>

#include <stdio.h>
#include "mlp.cuh"
#include "elman.cuh"
#include "lstm.cuh"
#include "eq_optimizer.cuh"
#include "dataset.cuh"
#include "marine_predators.cuh"
#include "political_optimizer.cuh"
#include "whale_optimization.cuh"
#include "pso.cuh"

// Entry point used to reproduce the CUDA metaheuristic experiments.
// It iterates over neural architectures, hidden sizes and optimizers, writes one
// log row per run, and dumps the best test predictions for downstream metrics.
constexpr int n_features_in = 2;
constexpr int lags = 168;
constexpr int output_size = 24;
constexpr int n_neural_networks = 30;
constexpr int blockSize = 1024;
constexpr int n_evaluations = 30000;
#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)

#ifndef SEED
#define SEED 42

#endif

// The seed is embedded in the server-side path so independent repetitions do
// not overwrite their logs or prediction dumps.
#define SERVER_PATH "/home/electra/logs/uruguay_" STR(SEED)

cudaError_t cudaStat;
cublasStatus_t blasstat;
cublasHandle_t handle;

int main(int argc, char* argv[]) {

    
    
    //std::vector<int> buildings_ids = {9, 11, 13, 40, 56, 59 };
    std::vector<int> buildings_ids = {0, 1, 2,  8,  9, 11, 13, 40, 56, 59 };
    //std::vector<int> buildings_ids = {10,0, 1, 2,  3,  4, 5, 6, 7, 8, 9, 10, 11, 12 };

#ifdef _SERVER_MODE
    std::string log_path = SERVER_PATH; // "aux.txt"; //
    std::string base_path = "/home/electra/datasets/uruguay_np_mhnn.txt"; //"F:\\EspacioElectra\\building"; //
#else
    std::string log_path = "log.txt";
    std::string base_path = "uruguay_np_mhnn.txt";
#endif



#ifdef _DEBUGGING
    // Single-run debugging path for inspecting one architecture/optimizer pair.
    NN* myNN;
    std::string path = "/home/electra/datasets/building9.txt";
    Dataset data(path, lags, n_features_in, output_size);

    myNN = new LSTM(97, n_neural_networks, data, SEED);
    float ms_training, mse_train, mse_test;
    auto myMH = PoliticalOptimizer(myNN, 8);
    ms_training = myMH.run_memetic(n_evaluations);
    mse_train = myNN->returnBestFitness();
    

    myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
    myNN->resetIntermediateStructures();
    myNN->updateFitness();
    
    data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());
    myNN->fitness_Compute();
    mse_test = myNN->returnBestFitnessByPos();

    cudaDeviceSynchronize();
    cudaDeviceReset();
    std::cout << mse_train << '\t' << mse_test << '\t' << std::endl;
    

#else
    // Production experiment path. Each line in the log stores the optimizer,
    // architecture, hidden size, training time, training MSE and test MSE.
    //std::string path = "F:\\EspacioElectra\\building1.txt"; // "F:\\EspacioElectra\\xforconvdebug.txt"

    std::ofstream output_file(log_path);
    output_file << "Algorithm" << " "  << "Architecture" << " " << "HiddenSize" << " " << "TrainingTime" << " " << "TrainingMSE" << " " << "TestMSE" << std::endl;
    //output_file << "Algorithm" << " " << "Building" << " " << "Architecture" << " " << "HiddenSize" << " " << "TrainingTime" << " " << "TrainingMSE" << " " << "TestMSE" << std::endl;
    cudaSetDevice((SEED + 1) % 2);
    
    
    /*
    for (int building : buildings_ids) {
        std::string path(base_path);
        path.append(std::to_string(building + 1));
        path.append(".txt");

     */
        

        std::string path(base_path);
        for (int nn_type = 0; nn_type < 3; ++nn_type) {
            std::string arch;
            // Architecture identifiers: 0 = MLP, 1 = Elman, 2 = LSTM.
            switch (nn_type) {
            case 0:
                arch = "mlp";
                break;
            case 1:
                arch = "elman";
                break;
            case 2:
                arch = "lstm";
                break;
                break;
            }
            int start = 1;
            // LSTM experiments start at 26 hidden units; all architectures stop
            // at 90 hidden units because the upper bound is exclusive.
            if (nn_type == 2) start = 26;
            for (int hidden_size = start; hidden_size < 91; ++hidden_size) {
                {
                    float mse_train, mse_test, ms_training;

                    NN* myNN;
                    
                    

                    std::string dump_file_name;
                    std::string algorithm;

                    // Every optimizer block follows the same evaluation protocol:
                    // train on the training partition, switch to test data, unscale
                    // predictions, dump the best output, recompute fitness and log it.

                    // Whale Optimization
                    {
                        Dataset data(path, lags, n_features_in, output_size);

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        algorithm = "whale";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));


                        auto myMH = WhaleOptimization(myNN, SEED);
                        ms_training = myMH.run(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;

                        /*
                        myNN->saveOutput();
                        FILE* ptr;

                        ptr = fopen("whale_mlp_1_1_1996", "rb");


                        float* data2 = new float[96 * data.getPaddedNSamplesTest()];
                        fread(data2, 96 * data.getPaddedNSamplesTest() * sizeof(float), 1, ptr);

                        for (int i = 0; i < 96 * data.getPaddedNSamplesTest(); ++i)
                            std::cout << data2[i] << '\n';

                        exit(0);
                        */
                        delete myNN;
                        cudaDeviceReset();
                    }

                    // Whale Optimization (Memetic)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "whale_mem";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = WhaleOptimization(myNN, SEED);
                        ms_training = myMH.run_memetic(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                    // Marine Predators (Normal)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "marine";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, 25, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, 25, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, 25, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = MarinePredators(myNN, SEED);
                        ms_training = myMH.run(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                    // Marine Predators (Memetic)

                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "marine_mem";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, 25, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, 25, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, 25, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = MarinePredators(myNN, SEED);
                        ms_training = myMH.run_memetic(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                    if (nn_type != 2) {
                        // Political Optimizer (Normal)
                        {
                            Dataset data(path, lags, n_features_in, output_size);
                            algorithm = "political";
                            dump_file_name = algorithm;
                            dump_file_name.append("_");
                            dump_file_name.append(arch);
                            dump_file_name.append("_");
                            //dump_file_name.append(std::to_string(building + 1));
                            dump_file_name.append("_");
                            dump_file_name.append(std::to_string(hidden_size));
                            dump_file_name.append("_");
                            dump_file_name.append(std::to_string(SEED));

                            switch (nn_type) {
                            case 0:
                                myNN = new MLP(hidden_size, 64, data, SEED);
                                break;
                            case 1:
                                myNN = new Elman(hidden_size, 64, data, SEED);
                                break;
                            case 2:
                                myNN = new LSTM(hidden_size, 64, data, SEED);
                                break;
                                break;
                            }

                            auto myMH = PoliticalOptimizer(myNN, 8, 1.0, SEED);
                            ms_training = myMH.run(n_evaluations);
                            mse_train = myNN->returnBestFitness();


                            myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                            myNN->resetIntermediateStructures();
                            myNN->updateFitness();

                            data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                            myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                            myNN->fitness_Compute();
                            mse_test = myNN->returnBestFitnessByPos();

                            //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                            output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                            delete myNN;
                            cudaDeviceReset();
                        }

                        // Political Optimizer (Memetic)
                        {
                            Dataset data(path, lags, n_features_in, output_size);
                            algorithm = "political_mem";
                            dump_file_name = algorithm;
                            dump_file_name.append("_");
                            dump_file_name.append(arch);
                            dump_file_name.append("_");
                            //dump_file_name.append(std::to_string(building + 1));
                            dump_file_name.append("_");
                            dump_file_name.append(std::to_string(hidden_size));
                            dump_file_name.append("_");
                            dump_file_name.append(std::to_string(SEED));

                            switch (nn_type) {
                            case 0:
                                myNN = new MLP(hidden_size, 64, data, SEED);
                                break;
                            case 1:
                                myNN = new Elman(hidden_size, 64, data, SEED);
                                break;
                            case 2:
                                myNN = new LSTM(hidden_size, 64, data, SEED);
                                break;
                                break;
                            }

                            auto myMH = PoliticalOptimizer(myNN, 8, 1.0, SEED);
                            ms_training = myMH.run_memetic(n_evaluations);
                            mse_train = myNN->returnBestFitness();


                            myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                            myNN->resetIntermediateStructures();
                            myNN->updateFitness();

                            data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                            myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                            myNN->fitness_Compute();
                            mse_test = myNN->returnBestFitnessByPos();

                            //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                            output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                            delete myNN;
                            cudaDeviceReset();
                        }
                    }

                    // PSO (Normal)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "pso";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = PSO(myNN, SEED);
                        ms_training = myMH.run(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }
                    // PSO (Memetic)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "pso_mem";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = PSO(myNN, SEED);
                        ms_training = myMH.run_memetic(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                    // Equilibrium Optimizer (Normal)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "eo";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = EquilibriumOptimizer(myNN, 2.0, 1.0, 0.5, SEED);
                        ms_training = myMH.run(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                    // Equilibrium Optimizer (Memetic)
                    {
                        Dataset data(path, lags, n_features_in, output_size);
                        algorithm = "eo_mem";
                        dump_file_name = algorithm;
                        dump_file_name.append("_");
                        dump_file_name.append(arch);
                        dump_file_name.append("_");
                        //dump_file_name.append(std::to_string(building + 1));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(hidden_size));
                        dump_file_name.append("_");
                        dump_file_name.append(std::to_string(SEED));

                        switch (nn_type) {
                        case 0:
                            myNN = new MLP(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 1:
                            myNN = new Elman(hidden_size, n_neural_networks, data, SEED);
                            break;
                        case 2:
                            myNN = new LSTM(hidden_size, n_neural_networks, data, SEED);
                            break;
                            break;
                        }

                        auto myMH = EquilibriumOptimizer(myNN, 2.0, 1.0, 0.5, SEED);
                        ms_training = myMH.run_memetic(n_evaluations);
                        mse_train = myNN->returnBestFitness();


                        myNN->changePartition(data.get_X_test(), data.get_Y_test(), data.getActualNSamplesTest(), data.getPaddedNSamplesTest());
                        myNN->resetIntermediateStructures();
                        myNN->updateFitness();

                        data.unscale_for_fitness(myNN->getOutputPointer(), myNN->getOutputStructureSize());

                        myNN->dumpFinalOutputToFile(dump_file_name.c_str());
                        myNN->fitness_Compute();
                        mse_test = myNN->returnBestFitnessByPos();

                        //output_file << algorithm << " " << std::to_string(building + 1) << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        output_file << algorithm << " " << arch << " " << hidden_size << " " << ms_training << " " << mse_train << " " << mse_test << std::endl;
                        delete myNN;
                        cudaDeviceReset();
                    }

                }


            }
        //}
    }
#endif
}
