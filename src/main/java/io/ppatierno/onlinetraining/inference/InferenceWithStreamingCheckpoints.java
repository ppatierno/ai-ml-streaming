/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.inference;

import ai.djl.MalformedModelException;
import ai.djl.Model;
import ai.djl.basicmodelzoo.basic.Mlp;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.training.util.ProgressBar;
import ai.djl.translate.NoopTranslator;
import ai.djl.translate.TranslateException;
import ai.djl.util.Progress;
import io.ppatierno.common.datasource.InferenceDataSource;
import io.ppatierno.common.datasource.InferenceDataSourceFactory;
import io.ppatierno.common.util.Arguments;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Demonstrates inference with continuously updated checkpoints from online learning.
 *
 * <p>This example complements the TrainOnlineWithStreamingData example by monitoring the
 * checkpoint directory and running inference as new checkpoints become available. It demonstrates:
 *
 * <ul>
 *   <li>Monitoring a directory for new model checkpoints
 *   <li>Hot-swapping models without restarting the application
 *   <li>Tracking model performance improvements over time
 *   <li>Running inference on a fixed set of inference samples to show progressive improvement
 * </ul>
 *
 * <p>Use Case: Run this alongside the training example to see real-time model improvement, or run
 * it standalone to monitor a deployed model being updated by a separate training process.
 */
public final class InferenceWithStreamingCheckpoints {

    private static final Logger logger =
            LoggerFactory.getLogger(InferenceWithStreamingCheckpoints.class);

    private static final int INPUT_SIZE = 784; // 28x28 images flattened
    private static final int NUM_CLASSES = 10; // digits 0-9
    private static final int INFERENCE_SET_SIZE = 1000; // Fixed inference samples for comparison
    private static final long CHECKPOINT_POLL_INTERVAL_MS = 5000; // Check every 5 seconds

    private InferenceWithStreamingCheckpoints() {}

    public static void main(String[] args) throws IOException, TranslateException {
        InferenceWithStreamingCheckpoints.runExample(args);
    }

    public static void runExample(String[] args) throws IOException, TranslateException {
        Arguments arguments = new Arguments().parseArgs(args);
        if (arguments == null) {
            return;
        }

        Path checkpointDir = Paths.get(arguments.getOutputDir(), "checkpoints");
        logger.info("Monitoring checkpoint directory: {}", checkpointDir.toAbsolutePath());

        // Wait for checkpoint directory and first checkpoint to appear
        if (!Files.exists(checkpointDir) || !hasCheckpointFiles(checkpointDir)) {
            logger.info(
                    "Checkpoint directory does not exist yet or is empty. "
                            + "Waiting for training to start...");
            logger.info("(You can run TrainOnlineWithStreamingData in another terminal)");

            // Poll until checkpoint directory with files appears
            int waitSeconds = 0;
            while (!Files.exists(checkpointDir) || !hasCheckpointFiles(checkpointDir)) {
                try {
                    Thread.sleep(5000); // Check every 5 seconds
                    waitSeconds += 5;
                    if (waitSeconds % 15 == 0) {
                        logger.info("Still waiting for checkpoints... ({}s elapsed)", waitSeconds);
                    }
                } catch (InterruptedException e) {
                    logger.info("Interrupted while waiting for checkpoints");
                    Thread.currentThread().interrupt();
                    return;
                }
            }
            logger.info("Checkpoint directory found! Starting monitoring...\n");
        }

        // Generate a fixed set of inference samples for consistent evaluation
        // To use Kafka instead of default, replace with:
        InferenceDataSource dataSource = InferenceDataSourceFactory.createKafka(
            "localhost:9092", "inference-data", "inference-group");
        //InferenceDataSource dataSource = InferenceDataSourceFactory.createDefault();
        
        try {
            List<InferenceDataSource.InferenceSample> inferenceSet =
                    dataSource.getInferenceSet(INFERENCE_SET_SIZE);
            logger.info("Generated inference set with {} samples", inferenceSet.size());

            // Monitor checkpoints and run inference
            monitorCheckpointsAndInfer(checkpointDir, inferenceSet, arguments);
        } finally {
            dataSource.close();
        }
    }

    /**
     * Monitors the checkpoint directory and runs inference as new checkpoints appear.
     *
     * @param checkpointDir directory containing checkpoints
     * @param inferenceSet fixed set of inference samples for evaluation
     * @param arguments command line arguments
     * @throws IOException if checkpoint loading fails
     * @throws TranslateException if inference fails
     */
    private static void monitorCheckpointsAndInfer(
            Path checkpointDir, List<InferenceDataSource.InferenceSample> inferenceSet, Arguments arguments)
            throws IOException, TranslateException {

        FileTime lastModified = null;
        int evaluationCount = 0;
        Map<String, Double> performanceHistory = new HashMap<>();

        logger.info("Starting checkpoint monitoring (polling every {} ms)...",
                CHECKPOINT_POLL_INTERVAL_MS);
        logger.info("Press Ctrl+C to stop monitoring\n");

        while (true) {
            try {
                // Check if checkpoint has been updated
                FileTime currentModified = getLastModifiedTime(checkpointDir);

                if (currentModified != null
                        && (lastModified == null || currentModified.compareTo(lastModified) > 0)) {

                    // New or updated checkpoint detected
                    lastModified = currentModified;

                    logger.info("=== Checkpoint Update Detected ===");
                    evaluateCheckpoint(
                            checkpointDir,
                            inferenceSet,
                            arguments,
                            evaluationCount++,
                            performanceHistory);
                    logger.info("");
                }

                // Wait before next check
                Thread.sleep(CHECKPOINT_POLL_INTERVAL_MS);

            } catch (InterruptedException e) {
                logger.info("Monitoring interrupted, shutting down...");
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                logger.error("Error during checkpoint evaluation", e);
                // Continue monitoring despite errors
            }
        }

        // Print final summary
        printPerformanceSummary(performanceHistory);
    }

    /**
     * Evaluates a checkpoint on the inference set.
     *
     * @param checkpointDir directory containing checkpoint
     * @param inferenceSet inference samples to run predictions on
     * @param arguments command line arguments
     * @param evaluationNum evaluation number
     * @param performanceHistory history of performance metrics
     * @throws IOException if model loading fails
     * @throws TranslateException if inference fails
     */
    private static void evaluateCheckpoint(
            Path checkpointDir,
            List<InferenceDataSource.InferenceSample> inferenceSet,
            Arguments arguments,
            int evaluationNum,
            Map<String, Double> performanceHistory)
            throws IOException, TranslateException, MalformedModelException {

        try (Model model = Model.newInstance("online-mlp", arguments.getEngine())) {
            // ============================================================================
            // ARCHITECTURE SELECTION - MUST MATCH TRAINING CONFIGURATION
            // ============================================================================
            // IMPORTANT: The architecture here MUST match what was used during training!
            // If you trained with MLP, use MLP here. If you trained with Linear, use Linear here.
            //
            // Option 1: MLP (Multi-Layer Perceptron) - for models trained with Adam (ACTIVE)
            Block block = new Mlp(INPUT_SIZE, NUM_CLASSES, new int[] {128, 64});

            // Option 2: LINEAR (Single Layer) - for models trained with PassiveAggressive (COMMENTED)
            // If you trained with PassiveAggressive and Linear model, uncomment this line
            // and comment out the MLP line above:
            // Block block = new SequentialBlock().add(Linear.builder().setUnits(NUM_CLASSES).build());
            
            model.setBlock(block);

            // Load the checkpoint
            model.load(checkpointDir, "online-mlp");

            // Extract metadata
            String batchCount = model.getProperty("BatchCount");
            String totalSamples = model.getProperty("TotalSamples");

            logger.info("Evaluation #{}: Loaded checkpoint", evaluationNum);
            logger.info("  Training Progress: {} batches, {} samples", batchCount, totalSamples);

            // Run inference on inference set
            int correct = 0;
            int total = 0;

            Progress progress = new ProgressBar();
            progress.reset("Inference", inferenceSet.size());

            try (NDManager manager = NDManager.newBaseManager(arguments.getEngine());
                    Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator())) {

                for (InferenceDataSource.InferenceSample sample : inferenceSet) {
                    NDList input = new NDList(manager.create(sample.features));

                    // Run inference
                    NDList result = predictor.predict(input);

                    // Get prediction
                    long predicted = result.singletonOrThrow().argMax().getLong();

                    if (predicted == sample.label) {
                        correct++;
                    }
                    total++;

                    progress.increment(1);
                }
            }

            // Calculate and display accuracy
            double accuracy = (double) correct / total * 100.0;
            logger.info("  Inference Accuracy: {}/{} ({}%)", correct, total, String.format("%.2f", accuracy));

            // Track performance over time
            String key = String.format("Eval_%03d (Batch %s)", evaluationNum, batchCount);
            performanceHistory.put(key, accuracy);

            // Show improvement trend
            if (evaluationNum > 0) {
                String prevKey =
                        String.format(
                                "Eval_%03d (Batch %s)", evaluationNum - 1, getPreviousBatchCount());
                Double prevAccuracy = performanceHistory.get(prevKey);
                if (prevAccuracy != null) {
                    double improvement = accuracy - prevAccuracy;
                    String trend = improvement > 0 ? "\u2191" : (improvement < 0 ? "\u2193" : "=");
                    logger.info(
                            "  Improvement: {} {} percentage points",
                            trend,
                            String.format("%.2f", Math.abs(improvement)));
                }
            }
        }
    }

    /**
     * Checks if the checkpoint directory contains any checkpoint files.
     *
     * @param checkpointDir checkpoint directory
     * @return true if directory contains files, false otherwise
     */
    private static boolean hasCheckpointFiles(Path checkpointDir) {
        if (!Files.exists(checkpointDir)) {
            return false;
        }

        try (DirectoryStream<Path> stream = Files.newDirectoryStream(checkpointDir)) {
            for (Path file : stream) {
                if (Files.isRegularFile(file)) {
                    return true; // Found at least one file
                }
            }
        } catch (IOException e) {
            return false;
        }

        return false; // Directory is empty
    }

    /**
     * Gets the last modified time of the checkpoint directory.
     *
     * @param checkpointDir checkpoint directory
     * @return last modified time, or null if directory is empty
     * @throws IOException if reading directory fails
     */
    private static FileTime getLastModifiedTime(Path checkpointDir) throws IOException {
        FileTime latest = null;

        try (DirectoryStream<Path> stream = Files.newDirectoryStream(checkpointDir)) {
            for (Path file : stream) {
                if (Files.isRegularFile(file)) {
                    FileTime modified = Files.getLastModifiedTime(file);
                    if (latest == null || modified.compareTo(latest) > 0) {
                        latest = modified;
                    }
                }
            }
        }

        return latest;
    }

    /**
     * Prints a summary of performance history.
     *
     * @param performanceHistory map of evaluation to accuracy
     */
    private static void printPerformanceSummary(Map<String, Double> performanceHistory) {
        if (performanceHistory.isEmpty()) {
            return;
        }

        logger.info("\n=== Performance Summary ===");
        List<Map.Entry<String, Double>> entries =
                new ArrayList<>(performanceHistory.entrySet());

        for (Map.Entry<String, Double> entry : entries) {
            logger.info("{}: {}%", entry.getKey(), String.format("%.2f", entry.getValue()));
        }
    }

    /**
     * Helper to get previous batch count (placeholder for tracking).
     *
     * @return empty string
     */
    private static String getPreviousBatchCount() {
        return ""; // Simplified for this example
    }
}

