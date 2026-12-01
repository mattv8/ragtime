UPDATE tool_configs
SET connection_config = (connection_config - 'pdm_tool_id' - 'pdm_approved_folders') ||
    jsonb_build_object('pdm_links', CASE
        WHEN NULLIF(connection_config->>'pdm_tool_id', '') IS NOT NULL THEN
            jsonb_build_array(jsonb_build_object(
                'pdm_tool_id', connection_config->>'pdm_tool_id',
                'allow_write', COALESCE(allow_write, false),
                'approved_folders', CASE
                    WHEN jsonb_typeof(connection_config->'pdm_approved_folders') = 'array'
                    THEN connection_config->'pdm_approved_folders'
                    ELSE '[]'::jsonb
                END
            ))
        ELSE '[]'::jsonb
    END)
WHERE tool_type = 'solidworks' AND NOT (connection_config ? 'pdm_links');

UPDATE tool_configs
SET connection_config = connection_config - 'pdm_tool_id' - 'pdm_approved_folders'
WHERE tool_type = 'solidworks'
    AND connection_config ? 'pdm_links'
    AND (connection_config ? 'pdm_tool_id' OR connection_config ? 'pdm_approved_folders');
