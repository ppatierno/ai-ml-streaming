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
 * Kafka-based data source that consumes training data from a Kafka topic.
 *
 * <p>This implementation reads training samples from a Kafka topic where each message contains:
 *
 * <ul>
 *   <li>features: array of float values representing the input data
 *   <li>label: integer representing the class label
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
 *
 * <p>The consumer accumulates messages until a full batch is available, then returns it for
 * training.
 */
public class KafkaDataSource implements DataSource {

    private static final Logger logger = LoggerFactory.getLogger(KafkaDataSource.class);

    private static final int MAX_BATCHES_ESTIMATE = 1000; // Estimate for progress tracking

    private final KafkaConsumer<String, String> consumer;
    private final int batchSize;
    private final Gson gson;
    private final Duration pollTimeout;
    private boolean closed;
    private long processedBatches;

    /**
     * Creates a new Kafka data source.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     * @param batchSize number of samples per batch
     */
    public KafkaDataSource(String bootstrapServers, String topic, String groupId, int batchSize) {
        this(bootstrapServers, topic, groupId, batchSize, Duration.ofSeconds(1));
    }

    /**
     * Creates a new Kafka data source with custom poll timeout.
     *
     * @param bootstrapServers Kafka bootstrap servers (e.g., "localhost:9092")
     * @param topic Kafka topic to consume from
     * @param groupId consumer group ID
     * @param batchSize number of samples per batch
     * @param pollTimeout timeout for polling Kafka
     */
    public KafkaDataSource(
            String bootstrapServers,
            String topic,
            String groupId,
            int batchSize,
            Duration pollTimeout) {
        this.batchSize = batchSize;
        this.pollTimeout = pollTimeout;
        this.gson = new Gson();
        this.closed = false;
        this.processedBatches = 0;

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
                "Kafka data source initialized: topic={}, groupId={}, batchSize={}",
                topic,
                groupId,
                batchSize);
    }

    @Override
    public boolean hasNext() {
        return !closed;
    }

    @Override
    public Batch nextBatch(NDManager manager) {
        if (closed) {
            throw new IllegalStateException("Data source has been closed");
        }

        List<TrainingSample> samples = new ArrayList<>();

        // Collect samples until we have a full batch
        while (samples.size() < batchSize) {
            ConsumerRecords<String, String> records = consumer.poll(pollTimeout);

            if (records.isEmpty()) {
                // If we have some samples but not a full batch, return what we have
                if (!samples.isEmpty()) {
                    logger.warn(
                            "Incomplete batch: expected {}, got {}. Returning partial batch.",
                            batchSize,
                            samples.size());
                    break;
                }
                // Otherwise, continue polling
                logger.debug("No records received, continuing to poll...");
                continue;
            }

            for (ConsumerRecord<String, String> record : records) {
                try {
                    TrainingSample sample = parseSample(record.value());
                    samples.add(sample);

                    if (samples.size() >= batchSize) {
                        break;
                    }
                } catch (Exception e) {
                    logger.error("Failed to parse message: {}", record.value(), e);
                }
            }
        }

        if (samples.isEmpty()) {
            throw new RuntimeException("No samples available from Kafka");
        }

        // Create batch from collected samples
        return createBatch(manager, samples);
    }

    /**
     * Parses a JSON message into a training sample.
     *
     * @param json JSON string containing features and label
     * @return parsed training sample
     */
    private TrainingSample parseSample(String json) {
        JsonObject obj = gson.fromJson(json, JsonObject.class);

        // Parse features array
        float[] features = gson.fromJson(obj.get("features"), float[].class);

        // Parse label
        int label = obj.get("label").getAsInt();

        return new TrainingSample(features, label);
    }

    /**
     * Creates a batch from a list of training samples.
     *
     * @param manager NDManager for creating arrays
     * @param samples list of training samples
     * @return a Batch ready for training
     */
    private Batch createBatch(NDManager manager, List<TrainingSample> samples) {
        // Create sub-manager for this batch
        NDManager batchManager = manager.newSubManager();
        batchManager.setName("kafka-batch");

        List<NDArray> dataList = new ArrayList<>();
        List<NDArray> labelList = new ArrayList<>();

        for (TrainingSample sample : samples) {
            dataList.add(batchManager.create(sample.features));
            labelList.add(batchManager.create(sample.label));
        }

        // Stack individual samples into batched arrays
        NDArray batchedData = NDArrays.stack(new NDList(dataList));
        NDArray batchedLabels = NDArrays.stack(new NDList(labelList));

        // Create NDLists for data and labels
        NDList data = new NDList(batchedData);
        NDList labels = new NDList(batchedLabels);

        processedBatches++;

        logger.debug("Created batch {} with {} samples", processedBatches, samples.size());

        // Create and return the batch
        return new Batch(
                batchManager,
                data,
                labels,
                samples.size(),
                Batchifier.STACK,
                Batchifier.STACK,
                processedBatches,
                MAX_BATCHES_ESTIMATE); // Estimate for progress tracking
    }

    @Override
    public void close() {
        if (!closed) {
            logger.info("Closing Kafka data source. Processed {} batches.", processedBatches);
            consumer.close();
            closed = true;
        }
    }

    /**
     * Internal class representing a single training sample.
     */
    private static class TrainingSample {
        final float[] features;
        final int label;

        TrainingSample(float[] features, int label) {
            this.features = features;
            this.label = label;
        }
    }
}

