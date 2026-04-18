/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.datasource;

import ai.djl.ndarray.NDManager;
import ai.djl.training.dataset.Batch;

/**
 * Interface for streaming data sources used in online learning.
 *
 * <p>Implementations of this interface provide batches of training data from various sources such
 * as:
 *
 * <ul>
 *   <li>Synthetic data generators (for testing and demos)
 *   <li>Apache Kafka topics
 *   <li>Amazon Kinesis streams
 *   <li>Live sensor feeds
 *   <li>Database change streams
 *   <li>Message queues
 * </ul>
 *
 * <p>The interface follows an iterator-like pattern where {@link #hasNext()} checks for data
 * availability and {@link #nextBatch(NDManager)} retrieves the next batch.
 */
public interface DataSource extends AutoCloseable {

    /**
     * Checks if more data is available from this source.
     *
     * <p>Implementations should check:
     *
     * <ul>
     *   <li>Connection status to the data source
     *   <li>Queue/buffer availability
     *   <li>Stream health
     *   <li>Any configured limits
     * </ul>
     *
     * @return true if more data is available, false otherwise
     */
    boolean hasNext();

    /**
     * Retrieves the next batch of training data from the source.
     *
     * <p>This method should:
     *
     * <ul>
     *   <li>Block until a full batch is available (or timeout)
     *   <li>Create a sub-manager from the provided manager for memory management
     *   <li>Return a properly formatted Batch with data and labels
     *   <li>Handle any source-specific errors appropriately
     * </ul>
     *
     * @param manager NDManager for creating arrays and managing memory
     * @return a Batch containing training data and labels
     * @throws RuntimeException if batch retrieval fails
     */
    Batch nextBatch(NDManager manager);

    /**
     * Closes the data source and releases any resources.
     *
     * <p>Implementations should clean up:
     *
     * <ul>
     *   <li>Network connections
     *   <li>File handles
     *   <li>Thread pools
     *   <li>Any other allocated resources
     * </ul>
     */
    @Override
    void close();
}

