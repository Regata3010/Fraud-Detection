-- Average Latency by Model Version
-- Measures the API response time (mean and p99) for different deployed models.
SELECT 
    model_version, 
    AVG(latency_ms) AS avg_latency_ms, 
    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_latency_ms,
    COUNT(*) AS total_samples
FROM predictions 
GROUP BY 1 
ORDER BY 1;
