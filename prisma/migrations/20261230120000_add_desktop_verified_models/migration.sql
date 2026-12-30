CREATE TABLE "desktop_verified_models" (
    "id" INTEGER NOT NULL,
    "catalog" JSONB NOT NULL,
    CONSTRAINT "desktop_verified_models_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "desktop_verified_models_singleton" CHECK ("id" = 1),
    CONSTRAINT "desktop_verified_models_size" CHECK (octet_length("catalog"::text) <= 262144)
);
