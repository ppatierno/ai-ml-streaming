/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.producer;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import org.apache.kafka.clients.producer.KafkaProducer;
import org.apache.kafka.clients.producer.ProducerConfig;
import org.apache.kafka.clients.producer.ProducerRecord;
import org.apache.kafka.common.serialization.StringSerializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Properties;
import java.util.Random;
import java.util.concurrent.ExecutionException;

/**
 * Kafka producer that generates synthetic training data and publishes it to a Kafka topic.
 *
 * <p>This application generates training samples with the same pattern as the DefaultDataSource,
 * allowing for testing and demonstration of the Kafka-based online learning pipeline.
 *
 * <p>Each message contains:
 *
 * <ul>
 *   <li>features: array of float values (784 dimensions for 28x28 images)
 *   <li>label: integer class label (0-9)
 * </ul>
 *
 * <p>Usage:
 *
 * <pre>
 * java io.ppatierno.producer.TrainingDataProducer \
 *   --bootstrap-servers localhost:9092 \
 *   --topic training-data \
 *   --samples 10000 \
 *   --rate 100
 * </pre>
 */
public class TrainingDataProducer {

    private static final Logger logger = LoggerFactory.getLogger(TrainingDataProducer.class);

    private static final int INPUT_SIZE = 784; // 28x28 images flattened
    private static final int NUM_CLASSES = 10; // digits 0-9

    private final KafkaProducer<String, String> producer;
    private final String topic;
    private final Gson gson;
    private final Random random;

    /**
     * Creates a new training data producer.
     *
     * @param bootstrapServers Kafka bootstrap servers
     * @param topic Kafka topic to produce to
     */
    public TrainingDataProducer(String bootstrapServers, String topic) {
        this(bootstrapServers, topic, 42L);
    }

    /**
     * Creates a new training data producer with custom random seed.
     *
     * @param bootstrapServers Kafka bootstrap servers
     * @param topic Kafka topic to produce to
     * @param seed random seed for reproducibility
     */
    public TrainingDataProducer(String bootstrapServers, String topic, long seed) {
        this.topic = topic;
        this.gson = new Gson();
        this.random = new Random(seed);

        // Configure Kafka producer
        Properties props = new Properties();
        props.put(ProducerConfig.BOOTSTRAP_SERVERS_CONFIG, bootstrapServers);
        props.put(ProducerConfig.KEY_SERIALIZER_CLASS_CONFIG, StringSerializer.class.getName());
        props.put(ProducerConfig.VALUE_SERIALIZER_CLASS_CONFIG, StringSerializer.class.getName());
        props.put(ProducerConfig.ACKS_CONFIG, "1");
        props.put(ProducerConfig.COMPRESSION_TYPE_CONFIG, "snappy");
        props.put(ProducerConfig.LINGER_MS_CONFIG, "10");
        props.put(ProducerConfig.BATCH_SIZE_CONFIG, "32768");

        this.producer = new KafkaProducer<>(props);

        logger.info("Training data producer initialized: topic={}", topic);
    }

    /**
     * Generates and sends training samples to Kafka.
     *
     * @param numSamples number of samples to generate
     * @param samplesPerSecond rate limit (0 for unlimited)
     * @throws InterruptedException if interrupted while sleeping
     * @throws ExecutionException if send fails
     */
    public void generateAndSend(int numSamples, int samplesPerSecond)
            throws InterruptedException, ExecutionException {
        logger.info("Starting to generate {} samples at {} samples/sec", numSamples, samplesPerSecond);

        long startTime = System.currentTimeMillis();
        int sentCount = 0;

        for (int i = 0; i < numSamples; i++) {
            // Generate training sample
            TrainingSample sample = generateSample();

            // Convert to JSON
            String json = sampleToJson(sample);

            // Send to Kafka
            ProducerRecord<String, String> record = new ProducerRecord<>(topic, json);
            producer.send(record).get(); // Synchronous send for simplicity

            sentCount++;

            // Log progress
            if (sentCount % 1000 == 0) {
                logger.info("Sent {} samples", sentCount);
            }

            // Rate limiting
            if (samplesPerSecond > 0) {
                long expectedTime = startTime + (sentCount * 1000L / samplesPerSecond);
                long currentTime = System.currentTimeMillis();
                long sleepTime = expectedTime - currentTime;
                if (sleepTime > 0) {
                    Thread.sleep(sleepTime);
                }
            }
        }

        producer.flush();
        long duration = System.currentTimeMillis() - startTime;
        double actualRate = sentCount * 1000.0 / duration;

        logger.info(
                "Completed: sent {} samples in {} ms ({} samples/sec)",
                sentCount,
                duration,
                String.format("%.2f", actualRate));
    }

    /**
     * Generates a single training sample with a learnable pattern.
     *
     * @return generated training sample
     */
    private TrainingSample generateSample() {
        float[] features = new float[INPUT_SIZE];
        int label = random.nextInt(NUM_CLASSES);

        for (int j = 0; j < INPUT_SIZE; j++) {
            // Moderate noise baseline
            float baseNoise = random.nextFloat() * 0.6f; // 0.0-0.6

            // Add moderate signal to 40% of relevant features
            if (j % NUM_CLASSES == label && random.nextFloat() < 0.4f) {
                features[j] = baseNoise + 0.25f + random.nextFloat() * 0.15f; // 0.25-0.40 boost
            } else {
                features[j] = baseNoise; // Just noise
            }
        }

        return new TrainingSample(features, label);
    }

    /**
     * Converts a training sample to JSON format.
     *
     * @param sample the training sample
     * @return JSON string
     */
    private String sampleToJson(TrainingSample sample) {
        JsonObject obj = new JsonObject();
        obj.add("features", gson.toJsonTree(sample.features));
        obj.addProperty("label", sample.label);
        return gson.toJson(obj);
    }

    /**
     * Closes the producer and releases resources.
     */
    public void close() {
        logger.info("Closing producer");
        producer.close();
    }

    /**
     * Main method for running the producer from command line.
     *
     * @param args command line arguments
     */
    public static void main(String[] args) {
        // Parse command line arguments
        String bootstrapServers = getArg(args, "--bootstrap-servers", "localhost:9092");
        String topic = getArg(args, "--topic", "training-data");
        int numSamples = Integer.parseInt(getArg(args, "--samples", "10000"));
        int samplesPerSecond = Integer.parseInt(getArg(args, "--rate", "100"));

        logger.info("Configuration:");
        logger.info("  Bootstrap servers: {}", bootstrapServers);
        logger.info("  Topic: {}", topic);
        logger.info("  Samples: {}", numSamples);
        logger.info("  Rate: {} samples/sec", samplesPerSecond);

        TrainingDataProducer producer = new TrainingDataProducer(bootstrapServers, topic);

        try {
            producer.generateAndSend(numSamples, samplesPerSecond);
        } catch (Exception e) {
            logger.error("Error generating/sending data", e);
            System.exit(1);
        } finally {
            producer.close();
        }
    }

    /**
     * Helper method to parse command line arguments.
     *
     * @param args all arguments
     * @param flag flag to look for
     * @param defaultValue default value if not found
     * @return argument value or default
     */
    private static String getArg(String[] args, String flag, String defaultValue) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equals(flag)) {
                return args[i + 1];
            }
        }
        return defaultValue;
    }

    /**
     * Internal class representing a training sample.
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

