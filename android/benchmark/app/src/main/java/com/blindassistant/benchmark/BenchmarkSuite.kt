package com.blindassistant.benchmark

import android.content.Context

object BenchmarkSuite {
    suspend fun execute(
        ctx: Context,
        sustainedOnly: Boolean = false,
        onProgress: suspend (String) -> Unit
    ): String {
        val cfg = ConfigLoader.load(ctx)
        val before = DeviceMetrics.capture(ctx)
        if (!BatteryGate.canStart(before.batteryPct, cfg.minBatteryPct)) {
            val msg = "REFUSED: Battery ${before.batteryPct}% < ${cfg.minBatteryPct}% minimum (charge phone first)."
            ReportWriter.write(ctx, cfg.reportFile, before, before, emptyList(), status = "refused_low_battery")
            return msg
        }

        val results = mutableListOf<ModelBenchmarkResult>()
        val sustainedTrace = mutableListOf<SustainedSample>()

        if (sustainedOnly || cfg.sustainedMode.enabled) {
            val target = cfg.onnxModels.firstOrNull { it.name == cfg.sustainedMode.modelName }
            if (target != null) {
                onProgress("Sustained ${target.name} (${cfg.sustainedMode.durationSeconds}s)")
                sustainedTrace.addAll(
                    OnnxRunner.runSustainedLoop(
                        ctx,
                        target,
                        cfg.sustainedMode.durationSeconds,
                        cfg.sustainedMode.sampleIntervalSeconds
                    )
                )
            }
        }

        if (!sustainedOnly) {
            for (delegate in cfg.delegates) {
                for (spec in cfg.onnxModels) {
                    onProgress("Running ${spec.name} [$delegate] x${cfg.repetitions}")
                    results.add(OnnxRunner.run(ctx, spec, cfg.warmupRuns, cfg.timedRuns, delegate, cfg.repetitions))
                }
                for (spec in cfg.tfliteModels) {
                    onProgress("Running ${spec.name} [$delegate] x${cfg.repetitions}")
                    results.add(LiteRtRunner.run(ctx, spec, cfg.warmupRuns, cfg.timedRuns, delegate, cfg.repetitions))
                }
            }
            for (kws in cfg.sherpaKwsModels) {
                onProgress("Running ${kws.name} x${cfg.repetitions}")
                results.add(SherpaKwsRunner.run(ctx, kws, cfg.warmupRuns, cfg.timedRuns, cfg.repetitions))
            }
            onProgress("Running mlkit_barcode")
            results.add(MlKitBarcodeRunner.run(ctx, cfg.barcodeWidth, cfg.barcodeHeight, cfg.warmupRuns, cfg.timedRuns))
            onProgress("Running mlkit_text")
            results.add(MlKitTextRunner.run(ctx, "en", cfg.warmupRuns))
            results.add(MlKitTextRunner.run(ctx, "ar", cfg.warmupRuns))
            onProgress("Running ${ImageQualityRunner.NAME} x${cfg.repetitions}")
            results.add(ImageQualityRunner.run(ctx, cfg.warmupRuns, cfg.repetitions))
        }

        val after = DeviceMetrics.capture(ctx)
        val saved = ReportWriter.write(ctx, cfg.reportFile, before, after, results, sustainedTrace)
        val head = "Device ${before.model} Temp ${before.tempC} to ${after.tempC} C"
        val thermal = "Thermal ${after.thermalStatus} Battery ${after.batteryPct} pct Charging=${after.isCharging}"
        val lines = results.map { MainActivity.formatLine(it) }
        val susInfo = if (sustainedTrace.isNotEmpty()) listOf("Sustained samples: ${sustainedTrace.size}") else emptyList()
        return (listOf(head, thermal) + lines + susInfo + "Saved ${saved.name}").joinToString("\n\n")
    }
}