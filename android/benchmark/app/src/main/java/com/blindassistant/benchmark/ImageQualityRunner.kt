package com.blindassistant.benchmark

import android.content.Context
import android.graphics.BitmapFactory
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

object ImageQualityRunner {
    const val NAME = "image_quality_opencv"
    const val DIR_NAME = "image-quality"
    const val MANIFEST_NAME = "image-quality.csv"
    const val REPORT_NAME = "image_quality_report.json"
    const val FEATURES_NAME = "image_quality_phone_features.csv"
    private val LABELS = listOf("sharp", "blur", "dark")

    private data class Case(val file: String, val label: String)

    fun run(context: Context, warmup: Int, repetitions: Int): ModelBenchmarkResult {
        val dir = File(context.getExternalFilesDir(null), DIR_NAME)
        val manifest = File(dir, MANIFEST_NAME)
        if (!manifest.isFile) {
            return ModelBenchmarkResult(NAME, "skipped", detail = "no image set at ${dir.absolutePath}")
        }
        val cases = parseManifest(manifest)
        val json = context.assets.open("image_quality_thresholds.json").bufferedReader().use { it.readText() }
        val thresholds = ImageQuality.loadThresholds(json)

        repeat(warmup) { pass(context, dir, cases, thresholds, record = false) }

        var first = true
        return BenchmarkHarness.measureRepeated(repetitions) {
            val record = first
            first = false
            pass(context, dir, cases, thresholds, record = record)
        }
    }

    private fun pass(
        context: Context,
        dir: File,
        cases: List<Case>,
        t: Thresholds,
        record: Boolean,
    ): ModelBenchmarkResult {
        val before = DeviceMetrics.capture(context)
        val times = ArrayList<Double>(cases.size)
        val rows = ArrayList<String>()
        val counts = Array(LABELS.size) { IntArray(LABELS.size) }

        for (c in cases) {
            val bmp = BitmapFactory.decodeFile(File(dir, c.file).absolutePath) ?: continue
            val t0 = System.nanoTime()
            val reading = ImageQuality.measure(bmp, t.longSide)
            val pred = ImageQuality.classify(reading, t).label()
            times.add((System.nanoTime() - t0) / 1_000_000.0)
            bmp.recycle()

            counts[LABELS.indexOf(c.label)][LABELS.indexOf(pred)]++
            if (record) {
                rows.add("${c.file},${c.label},$pred,${"%.3f".format(reading.sharpness)},${"%.3f".format(reading.brightness)}")
            }
        }

        val n = times.size
        if (n == 0) return ModelBenchmarkResult(NAME, "error", detail = "no readable images")

        val total = counts.sumOf { it.sum() }
        val correct = (0 until LABELS.size).sumOf { counts[it][it] }
        val acc = correct.toDouble() / total

        if (record) writeReport(context, t, counts, rows)

        val after = DeviceMetrics.capture(context)
        val delta = ((after.nativeHeapMb - before.nativeHeapMb) * 100.0).toLong() / 100.0
        return ModelBenchmarkResult(
            name = NAME,
            status = "ok",
            delegate = "cpu",
            stats = StatsCalculator.summarize(times),
            memDeltaMb = delta,
            tempBeforeC = before.tempC,
            tempAfterC = after.tempC,
            correctRate = acc,
            wrongRate = 1.0 - acc,
            total = total,
            correct = correct,
            detail = "per_image_ms_excl_decode;n=$n",
        )
    }

    private fun writeReport(context: Context, t: Thresholds, counts: Array<IntArray>, rows: List<String>) {
        val out = context.getExternalFilesDir(null) ?: return
        val cm = JSONArray()
        counts.forEach { row -> cm.put(JSONArray(row.toList())) }
        val recall = JSONObject()
        LABELS.forEachIndexed { i, l ->
            val rowSum = counts[i].sum()
            recall.put(l, if (rowSum == 0) 0.0 else counts[i][i].toDouble() / rowSum)
        }
        val report = JSONObject()
            .put("labels", JSONArray(LABELS))
            .put("confusion_rows_true_cols_pred", cm)
            .put("recall", recall)
            .put("min_brightness", t.minBrightness)
            .put("min_sharpness", t.minSharpness)
            .put("long_side", t.longSide)
        File(out, REPORT_NAME).writeText(report.toString(2))
        File(out, FEATURES_NAME).writeText("file,label,pred,sharpness,brightness\n" + rows.joinToString("\n"))
    }

    private fun parseManifest(f: File): List<Case> =
        f.readLines().drop(1).filter { it.isNotBlank() }.mapNotNull { line ->
            val cols = line.split(",")
            if (cols.size < 4) null else Case(cols[0].trim(), cols[3].trim())
        }

    private fun Quality.label(): String = when (this) {
        Quality.SHARP -> "sharp"
        Quality.BLUR -> "blur"
        Quality.DARK -> "dark"
    }
}