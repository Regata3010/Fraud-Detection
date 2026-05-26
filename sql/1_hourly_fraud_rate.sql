-- Hourly Fraud Rate
-- Calculates the percentage of transactions flagged as fraud per hour.
SELECT 
    DATE_TRUNC('hour', created_at) AS hour, 
    COUNT(*) AS total_transactions, 
    SUM(CASE WHEN prediction THEN 1 ELSE 0 END) AS fraud_transactions, 
    SUM(CASE WHEN prediction THEN 1 ELSE 0 END)::FLOAT / COUNT(*) AS fraud_rate 
FROM predictions 
GROUP BY 1 
ORDER BY 1 DESC;
