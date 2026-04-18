/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.inference;

import io.ppatierno.common.datasource.InferenceDataSource;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Default inference data source that generates synthetic inference samples.
 *
 * <p>This implementation generates a fixed set of inference samples with the same pattern as the
 * training data, allowing for consistent evaluation of model performance.
 *
 * <p>The generated samples use:
 *
 * <ul>
 *   <li>A fixed random seed (123) for reproducibility
 *   <li>The same feature generation pattern as training data
 *   <li>Ground-truth labels for accuracy calculation
 * </ul>
 */
public class DefaultInferenceDataSource implements InferenceDataSource {

    private static final int INPUT_SIZE = 784; // 28x28 images flattened
    private static final int NUM_CLASSES = 10; // digits 0-9
    private static final long DEFAULT_SEED = 123L; // Fixed seed for reproducibility

    private final long seed;

    /**
     * Creates a new default inference data source with the default seed.
     */
    public DefaultInferenceDataSource() {
        this(DEFAULT_SEED);
    }

    /**
     * Creates a new default inference data source with a custom seed.
     *
     * @param seed random seed for reproducibility
     */
    public DefaultInferenceDataSource(long seed) {
        this.seed = seed;
    }

    @Override
    public List<InferenceSample> getInferenceSet(int size) {
        List<InferenceSample> inferenceSet = new ArrayList<>(size);
        Random random = new Random(seed);

        for (int i = 0; i < size; i++) {
            float[] features = new float[INPUT_SIZE];
            int label = random.nextInt(NUM_CLASSES);

            for (int j = 0; j < INPUT_SIZE; j++) {
                // Match the training pattern: moderate signal
                // This uses the same pattern as the training data
                float baseNoise = random.nextFloat() * 0.6f; // 0.0-0.6

                // Add moderate signal to 40% of relevant features
                // This creates a detectable but not overwhelming pattern
                if (j % NUM_CLASSES == label && random.nextFloat() < 0.4f) {
                    features[j] = baseNoise + 0.25f + random.nextFloat() * 0.15f; // 0.25-0.40 boost
                } else {
                    features[j] = baseNoise; // Just noise
                }
            }

            inferenceSet.add(new InferenceSample(features, label));
        }

        return inferenceSet;
    }

    @Override
    public void close() {
        // No resources to clean up for the default implementation
    }
}

