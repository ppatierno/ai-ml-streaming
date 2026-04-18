/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.datasource;

import io.ppatierno.onlinetraining.training.DefaultDataSource;
import io.ppatierno.onlinetraining.training.KafkaDataSource;

/**
 * Factory class for creating different types of data sources.
 *
 * <p>This factory simplifies the creation of data sources and makes it easy to switch between
 * different implementations.
 *
 * <p>Example usage:
 *
 * <pre>
 * // Create default data source
 * DataSource dataSource = DataSourceFactory.createDefault(batchSize);
 *
 * // Create Kafka data source
 * DataSource dataSource = DataSourceFactory.createKafka(
 *     "localhost:9092",
 *     "training-data",
 *     "training-group",
 *     batchSize
 * );
 * </pre>
 */
public class DataSourceFactory {

    private DataSourceFactory() {
        // Utility class, prevent instantiation
    }

    /**
     * Creates a default data source that generates synthetic data.
     *
     * @param batchSize number of samples per batch
     * @return a new DefaultDataSource instance
     */
    public static DataSource createDefault(int batchSize) {
        return new DefaultDataSource(batchSize);
    }

    /**
     * Creates a default data source with a custom random seed.
     *
     * @param batchSize number of samples per batch
     * @param seed random seed for reproducibility
     * @return a new DefaultDataSource instance
     */
    public static DataSource createDefault(int batchSize, long seed) {
        return new DefaultDataSource(batchSize, seed);
    }

    /**
     * Creates a Kafka data source that consumes from a Kafka topic.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     * @param batchSize number of samples per batch
     * @return a new KafkaDataSource instance
     */
    public static DataSource createKafka(String bootstrapServers, String topic, String groupId, int batchSize) {
        return new KafkaDataSource(bootstrapServers, topic, groupId, batchSize);
    }
}

