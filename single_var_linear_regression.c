#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    uint64_t state;
} rng_state;

typedef struct {
    float *inputs;
    float *outputs;
    size_t length;
} regression_data;

static uint32_t rng_next_u32(rng_state *rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + 1;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

static void rng_seed(rng_state *rng, uint64_t seed) {
    rng->state = seed;
    (void)rng_next_u32(rng);
}

static float rng_uniform_01(rng_state *rng) {
    return (float)rng_next_u32(rng) / (float)UINT32_MAX;
}

static float make_noise(rng_state *rng) {
    return -0.1f + 0.2f * rng_uniform_01(rng);
}

static regression_data create_regression_data(size_t n_datapoints, rng_state *rng) {
    regression_data data;
    size_t i;

    data.inputs = malloc(n_datapoints * sizeof(*data.inputs));
    data.outputs = malloc(n_datapoints * sizeof(*data.outputs));
    data.length = n_datapoints;

    if (data.inputs == NULL || data.outputs == NULL) {
        free(data.inputs);
        free(data.outputs);
        data.inputs = NULL;
        data.outputs = NULL;
        data.length = 0;
        return data;
    }

    for (i = 0; i < n_datapoints; ++i) {
        data.inputs[i] = (float)i;
        data.outputs[i] = 2.0f * (float)i + make_noise(rng);
    }

    return data;
}

static void free_regression_data(regression_data *data) {
    free(data->inputs);
    free(data->outputs);
    data->inputs = NULL;
    data->outputs = NULL;
    data->length = 0;
}

static float single_var_ls_solution(const float *x, const float *y, size_t length) {
    size_t i;
    float numerator = 0.0f;
    float denominator = 0.0f;

    for (i = 0; i < length; ++i) {
        numerator += x[i] * y[i];
        denominator += x[i] * x[i];
    }

    return numerator / denominator;
}

int main(void) {
    const size_t n = 100000;
    regression_data data;
    rng_state rng;
    float beta_hat;

    rng_seed(&rng, (uint64_t)time(NULL));
    data = create_regression_data(n, &rng);
    if (data.inputs == NULL || data.outputs == NULL) {
        fprintf(stderr, "failed to allocate regression data\n");
        return 1;
    }

    beta_hat = single_var_ls_solution(data.inputs, data.outputs, data.length);
    printf("actual coefficient = %d\n", 2);
    printf("learned coefficient = %.6f\n", beta_hat);

    free_regression_data(&data);
    return 0;
}
