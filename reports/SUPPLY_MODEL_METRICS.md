# Supply Model Evaluation Metrics

**Target:** `supply_gap_kg`

### Test Set Performance

| Model             |     MAE |    RMSE |     WAPE |
|:------------------|--------:|--------:|---------:|
| Ridge Regression  | 10.5068 | 12.5261 | 0.478384 |
| Random Forest     | 10.5306 | 12.5965 | 0.479464 |
| Gradient Boosting | 10.8302 | 13.2862 | 0.493108 |

### Features Included
`unit_cost_inr_per_kg`, `selling_price_inr_per_kg`, `day_of_week_num`, `month`, `holiday`, `promotion`, `available_inventory_kg`, `produced_kg`, `batch_count`, `avg_wastage_percent`, `avg_quality_score_percent`, `avg_composite_risk_score`, `avg_storage_temperature_celsius`, `avg_humidity_percent`, `avg_storage_duration_hours`, `avg_delivery_time_days`, `avg_supplier_reliability_score`, `inventory_on_hand_kg`, `inventory_reserved_kg`, `inventory_committed_kg`, `damaged_inventory_kg`, `returned_inventory_kg`, `avg_daily_sales_inventory`, `forecast_next_30d_inventory`, `avg_days_of_inventory`, `reorder_point_kg`, `safety_stock_kg`, `avg_lead_time_days`, `inventory_value_usd`, `avg_supplier_ontime_pct`, `avg_demand_forecast_accuracy_pct`, `sku_count`, `inventory_snapshot_available`, `inventory_snapshot_age_days`, `wastage_snapshot_available`, `expired_loss_target_kg`, `wastage_target_kg`, `day`, `dayofweek`, `supply_gap_kg_lag_1`, `supply_gap_kg_lag_7`, `supply_gap_kg_lag_14`