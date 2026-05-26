-- Recent Drift Alerts
-- Identifies features with PSI scores exceeding the moderate threshold (0.1).
SELECT 
    feature_name, 
    MAX(psi_score) AS max_psi, 
    MAX(logged_at) AS last_alert 
FROM drift_log 
WHERE psi_score > 0.1 
GROUP BY 1 
ORDER BY max_psi DESC 
LIMIT 20;
