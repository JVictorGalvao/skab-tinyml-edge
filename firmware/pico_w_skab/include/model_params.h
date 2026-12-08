#ifndef MODEL_PARAMS_H
#define MODEL_PARAMS_H

#include <stdint.h>

// Origem do modelo: student_kd_pruned50_int8_warmup_100
// Protocolo SKAB: warmup_100 (centralizacao: session_warmup_mean, warmup: 100)

#define SKAB_WINDOW_SIZE 32
#define SKAB_NUM_FEATURES 8
#define SKAB_INPUT_ELEMENTS 256
#define SKAB_WARMUP_STEPS 100

static const char* const kSkabFeatureNames[SKAB_NUM_FEATURES] = {
  "Accelerometer1RMS",
  "Accelerometer2RMS",
  "Current",
  "Pressure",
  "Temperature",
  "Thermocouple",
  "Voltage",
  "Volume Flow RateRMS"
};

static const float kSkabNormMean[SKAB_NUM_FEATURES] = {
  0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f,
  0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f, 0.00000000e+00f
};

static const float kSkabNormStd[SKAB_NUM_FEATURES] = {
  2.38430567e-03f, 2.03563084e-03f, 4.91768901e-01f, 2.56422208e-01f,
  3.48356510e-01f, 1.26202952e-01f, 1.09914864e+01f, 9.45953393e-01f
};

static const float kSkabInputScale = 4.09118943e-02f;
static const int32_t kSkabInputZeroPoint = 3;
static const float kSkabOutputScale = 3.31080854e-02f;
static const int32_t kSkabOutputZeroPoint = -1;

static const float kSkabThresholdP99 = 3.97662140e+00f;
static const float kSkabThresholdP95 = 1.68070806e+00f;

#endif  // MODEL_PARAMS_H
