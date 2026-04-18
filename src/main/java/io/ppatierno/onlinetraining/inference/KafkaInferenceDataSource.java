/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.inference;

import io.ppatierno.common.datasource.InferenceDataSource;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import org.apache.kafka.clients.consumer.ConsumerConfig;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.clients.consumer.ConsumerRecords;
import org.apache.kafka.clients.consumer.KafkaConsumer;
import org.apache.kafka.common.serialization.StringDeserializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Properties;

/**
 * Kafka-based inference data source that consumes inference samples from a Kafka topic.
 *
 * <p>This implementation reads inference samples from a Kafka topic where each message contains:
 *
 * <ul>
 *   <li>features: array of float values representing the input data
 *   <li>label: integer representing the ground-truth class label
 * </ul>
 *
 * <p>Message format (JSON):
 *
 * <pre>
 * {
 *   "features": [0.1, 0.2, ..., 0.9],
 *   "label": 5
 * }
 * </pre>
 */
public class KafkaInferenceDataSource implements InferenceDataSource {

    private static final Logger logger = LoggerFactory.getLogger(KafkaInferenceDataSource.class);

    private final KafkaConsumer<String, String> consumer;
    private final Gson gson;
    private final Duration pollTimeout;
    private boolean closed;

    /**
     * Creates a new Kafka inference data source.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     */
    public KafkaInferenceDataSource(String bootstrapServers, String topic, String groupId) {
        this(bootstrapServers, topic, groupId, Duration.ofSeconds(1));
    }

    /**
     * Creates a new Kafka inference data source with custom poll timeout.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     * @param pollTimeout timeout for polling Kafka
     */
    public KafkaInferenceDataSource(
            String bootstrapServers, String topic, String groupId, Duration pollTimeout) {
        this.pollTimeout = pollTimeout;
        this.gson = new Gson();
        this.closed = false;

        // Configure Kafka consumer
        Properties props = new Properties();
        props.put(ConsumerConfig.BOOTSTRAP_SERVERS_CONFIG, bootstrapServers);
        props.put(ConsumerConfig.GROUP_ID_CONFIG, groupId);
        props.put(ConsumerConfig.KEY_DESERIALIZER_CLASS_CONFIG, StringDeserializer.class.getName());
        props.put(ConsumerConfig.VALUE_DESERIALIZER_CLASS_CONFIG, StringDeserializer.class.getName());
        props.put(ConsumerConfig.AUTO_OFFSET_RESET_CONFIG, "earliest");
        props.put(ConsumerConfig.ENABLE_AUTO_COMMIT_CONFIG, "true");
        props.put(ConsumerConfig.AUTO_COMMIT_INTERVAL_MS_CONFIG, "1000");

        this.consumer = new KafkaConsumer<>(props);
        this.consumer.subscribe(Collections.singletonList(topic));

        logger.info(
                "Kafka inference data source initialized: topic={}, groupId={}", topic, groupId);
    }

    @Override
    public List<InferenceSample> getInferenceSet(int size) {
        if (closed) {
            throw new IllegalStateException("Data source has been closed");
        }

        List<InferenceSample> samples = new ArrayList<>();
        logger.info("Reading {} inference samples from Kafka...", size);

        // Collect samples until we have the requested size
        while (samples.size() < size) {
            ConsumerRecords<String, String> records = consumer.poll(pollTimeout);

            if (records.isEmpty()) {
                // If we have some samples but not enough, log a warning
                if (!samples.isEmpty()) {
                    logger.warn(
                            "Incomplete inference set: expected {}, got {}. Returning partial set.",
                            size,
                            samples.size());
                    break;
                }
                // Otherwise, continue polling
                logger.debug("No records received, continuing to poll...");
                continue;
            }

            for (ConsumerRecord<String, String> record : records) {
                try {
                    InferenceSample sample = parseSample(record.value());
                    samples.add(sample);

                    if (samples.size() >= size) {
                        break;
                    }
                } catch (Exception e) {
                    logger.error("Failed to parse message: {}", record.value(), e);
                }
            }
        }

        if (samples.isEmpty()) {
            throw new RuntimeException("No inference samples available from Kafka");
        }

        logger.info("Successfully read {} inference samples from Kafka", samples.size());
        return samples;
    }

    /**
     * Parses a JSON message into an inference sample.
     *
     * @param json JSON string containing features and label
     * @return parsed inference sample
     */
    private InferenceSample parseSample(String json) {
        JsonObject obj = gson.fromJson(json, JsonObject.class);

        // Parse features array
        float[] features = gson.fromJson(obj.get("features"), float[].class);

        // Parse label
        int label = obj.get("label").getAsInt();

        return new InferenceSample(features, label);
    }

    @Override
    public void close() {
        if (!closed) {
            logger.info("Closing Kafka inference data source");
            consumer.close();
            closed = true;
        }
    }
}

