-- Space-time pair search: candidates joined against the full, unfiltered pool.
-- Written in the common subset of the DuckDB and BigQuery dialects.
--
-- Placeholders filled in by lenssn.stage3_pairs:
--   {candidates}        candidate objects
--   {pool}              the companion pool
--   {candidate_pixels}  (diaObjectId, healpix9): each candidate's order-9
--                       pixel and its 8 neighbours
--   {radius_arcsec_min} {radius_arcsec} {time_gap_days_max}

WITH matched AS (
  SELECT
    c.diaObjectId AS id_a,
    p.diaObjectId AS id_b,
    c.ra          AS ra_a,
    c.dec         AS dec_a,
    p.ra          AS ra_b,
    p.dec         AS dec_b,
    c.firstDiaSourceMjdTai AS first_a,
    c.lastDiaSourceMjdTai  AS last_a,
    p.firstDiaSourceMjdTai AS first_b,
    p.lastDiaSourceMjdTai  AS last_b,

    -- Great-circle separation in arcsec (haversine).
    (3600.0 * 180.0 / ACOS(-1)) * 2.0 * ASIN(SQRT(
        POWER(SIN(((p.dec - c.dec) * ACOS(-1) / 180.0) / 2.0), 2)
      + COS(c.dec * ACOS(-1) / 180.0)
      * COS(p.dec * ACOS(-1) / 180.0)
      * POWER(SIN(((p.ra - c.ra) * ACOS(-1) / 180.0) / 2.0), 2)
    )) AS separation_arcsec,

    -- Gap between the two activity intervals [first, last], in days;
    -- 0 when they overlap.
    GREATEST(
      0.0,
      GREATEST(c.firstDiaSourceMjdTai, p.firstDiaSourceMjdTai)
      - LEAST(c.lastDiaSourceMjdTai, p.lastDiaSourceMjdTai)
    ) AS time_gap_days

  FROM {candidate_pixels} AS cp
  JOIN {candidates} AS c
    ON c.diaObjectId = cp.diaObjectId
  JOIN {pool} AS p
    ON p.healpix9 = cp.healpix9
  -- Exclude self-pairs.
  WHERE c.diaObjectId <> p.diaObjectId
)

-- Columns follow the orientation of object_id_1 / object_id_2.
SELECT
  LEAST(id_a, id_b)    AS object_id_1,
  GREATEST(id_a, id_b) AS object_id_2,
  CASE WHEN id_a < id_b THEN ra_a    ELSE ra_b    END AS ra_1,
  CASE WHEN id_a < id_b THEN dec_a   ELSE dec_b   END AS dec_1,
  CASE WHEN id_a < id_b THEN ra_b    ELSE ra_a    END AS ra_2,
  CASE WHEN id_a < id_b THEN dec_b   ELSE dec_a   END AS dec_2,
  CASE WHEN id_a < id_b THEN first_a ELSE first_b END AS first_mjd_1,
  CASE WHEN id_a < id_b THEN last_a  ELSE last_b  END AS last_mjd_1,
  CASE WHEN id_a < id_b THEN first_b ELSE first_a END AS first_mjd_2,
  CASE WHEN id_a < id_b THEN last_b  ELSE last_a  END AS last_mjd_2,
  separation_arcsec,
  time_gap_days
FROM matched
WHERE separation_arcsec >= {radius_arcsec_min}
  AND separation_arcsec <= {radius_arcsec}
  AND time_gap_days < {time_gap_days_max}
-- Keep one of the symmetric pairs (A,B) and (B,A).
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY LEAST(id_a, id_b), GREATEST(id_a, id_b)
  ORDER BY id_a
) = 1
