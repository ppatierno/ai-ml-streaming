/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.datasource;

import java.util.List;

/**
 * Interface for inference data sources.
 *
 * <p>Implementations of this interface provide inference samples from various sources such as:
 *
 * <ul>
 *   <li>Synthetic data generators (for testing and demos)
 *   <li>Apache Kafka topics
 *   <li>File systems
 *   <li>Databases
 *   <li>Live data streams
 * </ul>
 *
 * <p>Unlike training data sources that provide batches continuously, inference data sources
 * typically provide a fixed set of samples for evaluation purposes.
 */
public interface InferenceDataSource extends AutoCloseable {

    /**
     * Generates or retrieves a set of inference samples.
     *
     * <p>This method should:
     *
     * <ul>
     *   <li>Return a consistent set of samples for reproducible evaluation
     *   <li>Include ground-truth labels for accuracy calculation
     *   <li>Use the same data distribution as training data
     * </ul>
     *
     * @param size number of inference samples to generate/retrieve
     * @return list of inference samples with features and labels
     */
    List<InferenceSample> getInferenceSet(int size);

    /**
     * Closes the data source and releases any resources.
     *
     * <p>Implementations should clean up:
     *
     * <ul>
     *   <li>Network connections
     *   <li>File handles
     *   <li>Any other allocated resources
     * </ul>
     */
    @Override
    void close();

    /**
     * Represents a single inference sample with features and ground-truth label.
     */
    class InferenceSample {
        public final float[] features;
        public final int label;

        public InferenceSample(float[] features, int label) {
            this.features = features;
            this.label = label;
        }
    }
}

