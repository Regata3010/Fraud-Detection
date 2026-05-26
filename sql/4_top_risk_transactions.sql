-- Top Risk Transactions Today
-- Retrieves the transactions with the highest fraud probability processed in the last 24 hours.
SELECT 
    transaction_id, 
    fraud_probability, 
    latency_ms,
    created_at 
FROM predictions 
WHERE created_at >= NOW() - INTERVAL '1 day' 
ORDER BY fraud_probability DESC 
LIMIT 10;
