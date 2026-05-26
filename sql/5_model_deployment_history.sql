-- Model Deployment History
-- Tracks the performance metrics and deployment dates of different model versions.
SELECT 
    version, 
    auc, 
    recall, 
    fpr, 
    trigger_reason, 
    deployed_at 
FROM model_versions 
ORDER BY deployed_at DESC;
