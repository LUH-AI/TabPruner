-- Select tabpfn_pruning_db before importing. Pause other writers.
-- Raw measurements remain unchanged. Re-run after adding or changing steps.
DELIMITER $$
CREATE PROCEDURE correct_final_memory()
BEGIN
    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        ROLLBACK;
        DROP TEMPORARY TABLE IF EXISTS memory_values, memory_baselines, memory_groups, memory_drops;
        RESIGNAL;
    END;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = DATABASE()
          AND table_name = 'tabpfn_pruning_final__pipeline_steps'
          AND column_name = 'memory_bytes_raw_fixed'
    ) THEN
        ALTER TABLE tabpfn_pruning_final__pipeline_steps
            ADD COLUMN memory_bytes_raw_fixed DOUBLE NULL;
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = DATABASE()
          AND table_name = 'tabpfn_pruning_final__pipeline_steps'
          AND column_name = 'memory_raw_status'
    ) THEN
        ALTER TABLE tabpfn_pruning_final__pipeline_steps
            ADD COLUMN memory_raw_status VARCHAR(64) NULL;
    END IF;

    CREATE TEMPORARY TABLE memory_baselines (
        task_id INT PRIMARY KEY, base_bytes BIGINT NOT NULL
    );
    -- User-supplied estimates, not measured checkpoint sizes.
    INSERT INTO memory_baselines VALUES
        (363612,101074361),(363613,101060985),(363614,91065337),
        (363615,91042233),(363616,91028153),(363618,18768621),
        (363619,18763117),(363620,18589357),(363621,54444335),
        (363623,54479343),(363624,54439855),(363625,42300345),
        (363626,42298361),(363627,42301753),(363628,207597),
        (363629,207405),(363630,207725),(363631,45013241),
        (363632,45026297),(363671,45015801),(363672,44676025),
        (363673,44679417),(363674,44678841),(363675,469997),
        (363676,477997),(363677,474733),(363678,101227321),
        (363679,101663289),(363681,100881529),(363682,89176185),
        (363683,89089785),(363684,89039225),(363685,15817645),
        (363686,15880173),(363689,15782957),(363704,44126137),
        (363705,44124857),(363706,44126457),(363707,43905529),
        (363708,43908217),(363711,43910201),(363712,156781);

    CREATE TEMPORARY TABLE memory_groups (
        experiment_id INT PRIMARY KEY,
        row_count BIGINT,
        valid_count BIGINT,
        distinct_raw BIGINT,
        tbp_count BIGINT,
        sequence_valid BOOLEAN,
        base_bytes BIGINT NULL,
        status VARCHAR(64) NULL
    );
    CREATE TEMPORARY TABLE memory_drops (
        experiment_id INT PRIMARY KEY, plausible BOOLEAN
    );

    START TRANSACTION;
    INSERT INTO memory_groups
    SELECT p.ID, COUNT(*),
        SUM(CASE WHEN s.memory_bytes_raw > 0 THEN 1 ELSE 0 END),
        COUNT(DISTINCT CASE WHEN s.memory_bytes_raw > 0 THEN s.memory_bytes_raw END),
        SUM(CASE WHEN UPPER(TRIM(s.kind)) = 'TBP' THEN 1 ELSE 0 END),
        (COUNT(s.step) = COUNT(*) AND COUNT(DISTINCT s.step) = COUNT(*)
         AND SUM(CASE WHEN UPPER(TRIM(s.kind)) = 'BASE' THEN 1 ELSE 0 END) = 1
         AND MIN(CASE WHEN UPPER(TRIM(s.kind)) = 'BASE' THEN s.step END) = MIN(s.step)),
        b.base_bytes, NULL
    FROM tabpfn_pruning_final__pipeline_steps AS s
    JOIN tabpfn_pruning_final AS p ON p.ID = s.experiment_id
    LEFT JOIN memory_baselines AS b ON b.task_id = p.openml_task_id
    WHERE BINARY TRIM(p.context) = BINARY 'TabICLv2'
    GROUP BY p.ID, b.base_bytes;

    -- Previous step means the previous recorded step, not necessarily step - 1.
    INSERT INTO memory_drops
    SELECT s.experiment_id,
        MIN(CASE WHEN prev.memory_bytes_raw > 0 AND s.memory_bytes_raw > 0
            AND ABS((prev.memory_bytes_raw * 1.0 - s.memory_bytes_raw) - 8589207)
                <= 8589207 * 0.02 THEN 1 ELSE 0 END)
    FROM tabpfn_pruning_final__pipeline_steps AS s
    JOIN memory_groups AS g ON g.experiment_id = s.experiment_id
    LEFT JOIN tabpfn_pruning_final__pipeline_steps AS prev
        ON prev.experiment_id = s.experiment_id
        AND prev.step = (
            SELECT MAX(prior.step)
            FROM tabpfn_pruning_final__pipeline_steps AS prior
            WHERE prior.experiment_id = s.experiment_id AND prior.step < s.step
        )
    WHERE g.sequence_valid = 1 AND g.distinct_raw > 1
        AND UPPER(TRIM(s.kind)) = 'TBP'
    GROUP BY s.experiment_id;

    UPDATE memory_groups AS g
    LEFT JOIN memory_drops AS d ON d.experiment_id = g.experiment_id
    SET g.status = CASE
        WHEN g.tbp_count = 0 THEN 'original_unverified_no_tbp'
        WHEN COALESCE(g.sequence_valid, 0) = 0 THEN 'unresolved_step_sequence'
        WHEN g.distinct_raw > 1 THEN
            CASE WHEN g.valid_count = g.row_count AND d.plausible = 1
                THEN 'measured_plausible_tbp' ELSE 'original_unverified_changing' END
        WHEN g.base_bytes IS NULL THEN 'unresolved_missing_baseline'
        WHEN g.base_bytes - g.tbp_count * 8589207 <= 0 THEN 'unresolved_invalid_estimate'
        WHEN g.valid_count = 0 THEN 'estimated_missing'
        ELSE 'estimated_constant_tbp'
    END;

    -- Materialize estimates before updating the source table (MySQL 5.7).
    CREATE TEMPORARY TABLE memory_values (
        ID INT PRIMARY KEY, fixed_bytes DOUBLE NULL, status VARCHAR(64) NOT NULL
    );
    INSERT INTO memory_values
    SELECT s.ID,
        CASE
            WHEN g.status LIKE 'unresolved_%' THEN NULL
            WHEN g.status IN ('estimated_missing', 'estimated_constant_tbp') THEN
                g.base_bytes - 8589207 * (
                    SELECT COUNT(*) FROM tabpfn_pruning_final__pipeline_steps AS prior
                    WHERE prior.experiment_id = s.experiment_id
                      AND prior.step <= s.step AND UPPER(TRIM(prior.kind)) = 'TBP'
                )
            WHEN g.experiment_id IS NOT NULL THEN
                CASE WHEN s.memory_bytes_raw > 0 THEN s.memory_bytes_raw ELSE NULL END
            ELSE s.memory_bytes_raw
        END,
        COALESCE(g.status, 'original_other_model')
    FROM tabpfn_pruning_final__pipeline_steps AS s
    LEFT JOIN memory_groups AS g ON g.experiment_id = s.experiment_id;

    UPDATE tabpfn_pruning_final__pipeline_steps AS s
    JOIN memory_values AS v ON v.ID = s.ID
    SET s.memory_bytes_raw_fixed = v.fixed_bytes, s.memory_raw_status = v.status;
    COMMIT;

    SELECT memory_raw_status, COUNT(*) AS steps,
        COUNT(DISTINCT experiment_id) AS experiments,
        SUM(memory_bytes_raw_fixed IS NULL) AS missing_values
    FROM tabpfn_pruning_final__pipeline_steps
    GROUP BY memory_raw_status ORDER BY memory_raw_status;

    DROP TEMPORARY TABLE memory_values, memory_drops, memory_groups, memory_baselines;
END$$
DELIMITER ;
CALL correct_final_memory();
DROP PROCEDURE correct_final_memory;
