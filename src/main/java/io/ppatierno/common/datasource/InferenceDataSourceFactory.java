/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.datasource;

import io.ppatierno.onlinetraining.inference.DefaultInferenceDataSource;
import io.ppatierno.onlinetraining.inference.KafkaInferenceDataSource;

/**
 * Factory class for creating different types of inference data sources.
 *
 * <p>This factory simplifies the creation of inference data sources and makes it easy to switch
 * between different implementations.
 *
 * <p>Example usage:
 *
 * <pre>
 * // Create default inference data source
 * InferenceDataSource dataSource = InferenceDataSourceFactory.createDefault();
 *
 * // Create Kafka inference data source
 * InferenceDataSource dataSource = InferenceDataSourceFactory.createKafka(
 *     "localhost:9092",
 *     "inference-data",
 *     "inference-group"
 * );
 * </pre>
 */
public class InferenceDataSourceFactory {

    private InferenceDataSourceFactory() {
        // Utility class, prevent instantiation
    }

    /**
     * Creates a default inference data source that generates synthetic data.
     *
     * @return a new DefaultInferenceDataSource instance
     */
    public static InferenceDataSource createDefault() {
        return new DefaultInferenceDataSource();
    }

    /**
     * Creates a default inference data source with a custom random seed.
     *
     * @param seed random seed for reproducibility
     * @return a new DefaultInferenceDataSource instance
     */
    public static InferenceDataSource createDefault(long seed) {
        return new DefaultInferenceDataSource(seed);
    }

    /**
     * Creates a Kafka inference data source that consumes from a Kafka topic.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     * @return a new KafkaInferenceDataSource instance
     */
    public static InferenceDataSource createKafka(
            String bootstrapServers, String topic, String groupId) {
        return new KafkaInferenceDataSource(bootstrapServers, topic, groupId);
    }
}

