/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.training;

import io.ppatierno.common.datasource.DataSource;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.training.dataset.Batch;
import ai.djl.translate.Batchifier;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Default data source that generates synthetic training data on-the-fly.
 *
 * <p>This implementation simulates a streaming data source by generating random data with a
 * learnable pattern. It's useful for:
 *
 * <ul>
 *   <li>Testing and demonstration purposes
 *   <li>Benchmarking online learning algorithms
 *   <li>Development without requiring external data sources
 * </ul>
 *
 * <p>The generated data includes:
 *
 * <ul>
 *   <li>Random features with moderate noise
 *   <li>A detectable pattern based on the label
 *   <li>Realistic delays simulating network data arrival
 * </ul>
 */
public class DefaultDataSource implements DataSource {

    private static final int INPUT_SIZE = 784; // 28x28 images flattened
    private static final int NUM_CLASSES = 10; // digits 0-9
    private static final int MAX_SIMULATED_BATCHES = 1000;

    private final Random random;
    private final int batchSize;
    private int generatedBatches;

    /**
     * Creates a new default data source.
     *
     * @param batchSize the number of samples per batch
     */
    public DefaultDataSource(int batchSize) {
        this.random = new Random(42); // Fixed seed for reproducibility
        this.batchSize = batchSize;
        this.generatedBatches = 0;
    }

    /**
     * Creates a new default data source with a custom random seed.
     *
     * @param batchSize the number of samples per batch
     * @param seed random seed for reproducibility
     */
    public DefaultDataSource(int batchSize, long seed) {
        this.random = new Random(seed);
        this.batchSize = batchSize;
        this.generatedBatches = 0;
    }

    @Override
    public boolean hasNext() {
        return generatedBatches < MAX_SIMULATED_BATCHES;
    }

    @Override
    public Batch nextBatch(NDManager manager) {
        // Simulate realistic delay as if receiving data from network
        // Sleep time is proportional to batch size: larger batches take longer to collect
        // Using 30ms per sample simulates ~33 samples/second arrival rate
        int sleepTimeMs = batchSize * 30;
        try {
            Thread.sleep(sleepTimeMs);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted while waiting for batch", e);
        }

        // Create sub-manager for this batch (important for memory management)
        NDManager batchManager = manager.newSubManager();
        batchManager.setName("batch");

        // Generate random data simulating streaming inputs
        List<NDArray> dataList = new ArrayList<>();
        List<NDArray> labelList = new ArrayList<>();

        for (int i = 0; i < batchSize; i++) {
            // Generate synthetic data with a moderate, learnable pattern
            // Balanced between too easy (instant 100%) and too hard (can't learn)
            float[] features = new float[INPUT_SIZE];
            int label = random.nextInt(NUM_CLASSES);

            for (int j = 0; j < INPUT_SIZE; j++) {
                // Moderate noise baseline
                float baseNoise = random.nextFloat() * 0.6f; // 0.0-0.6

                // Add moderate signal to 40% of relevant features
                // This creates a detectable but not overwhelming pattern
                if (j % NUM_CLASSES == label && random.nextFloat() < 0.4f) {
                    features[j] = baseNoise + 0.25f + random.nextFloat() * 0.15f; // 0.25-0.40 boost
                } else {
                    features[j] = baseNoise; // Just noise
                }
            }

            dataList.add(batchManager.create(features));
            labelList.add(batchManager.create(label));
        }

        // Stack individual samples into batched arrays
        NDArray batchedData = NDArrays.stack(new NDList(dataList));
        NDArray batchedLabels = NDArrays.stack(new NDList(labelList));

        // Create NDLists for data and labels
        NDList data = new NDList(batchedData);
        NDList labels = new NDList(batchedLabels);

        generatedBatches++;

        // Create and return the batch
        // Note: Using Batchifier.STACK is important for splitting across devices
        return new Batch(
                batchManager,
                data,
                labels,
                batchSize,
                Batchifier.STACK,
                Batchifier.STACK,
                generatedBatches,
                MAX_SIMULATED_BATCHES);
    }

    @Override
    public void close() {
        // No resources to clean up for the default implementation
    }
}

