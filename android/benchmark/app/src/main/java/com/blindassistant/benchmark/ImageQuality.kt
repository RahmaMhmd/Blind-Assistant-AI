package com.blindassistant.benchmark

import android.graphics.Bitmap
import android.graphics.Color
import org.json.JSONObject
import kotlin.math.roundToInt

data class Thresholds(
    val longSide: Int,
    val minSharpness: Double,
    val minBrightness: Double,
)

data class Reading(val sharpness: Double, val brightness: Double)

enum class Quality { SHARP, BLUR, DARK }

object ImageQuality {

    fun loadThresholds(json: String): Thresholds {
        val o = JSONObject(json)
        return Thresholds(
            longSide = o.getInt("long_side"),
            minSharpness = o.getDouble("min_sharpness"),
            minBrightness = o.getDouble("min_brightness"),
        )
    }

    fun measure(src: Bitmap, longSide: Int): Reading {
        val img = scaleToLongSide(src, longSide)
        val w = img.width
        val h = img.height
        val px = IntArray(w * h)
        img.getPixels(px, 0, w, 0, 0, w, h)
        if (img !== src) img.recycle()

        val gray = DoubleArray(w * h) { i ->
            val c = px[i]
            Math.round(0.299 * Color.red(c) + 0.587 * Color.green(c) + 0.114 * Color.blue(c)).toDouble()
        }
        return Reading(sharpness(gray, w, h), gray.average())
    }

    fun classify(r: Reading, t: Thresholds): Quality = when {
        r.brightness < t.minBrightness -> Quality.DARK
        r.sharpness < t.minSharpness -> Quality.BLUR
        else -> Quality.SHARP
    }

    private fun scaleToLongSide(src: Bitmap, longSide: Int): Bitmap {
        val long = maxOf(src.width, src.height)
        if (long <= longSide) return src
        val s = longSide.toDouble() / long
        return Bitmap.createScaledBitmap(
            src,
            (src.width * s).roundToInt(),
            (src.height * s).roundToInt(),
            true,
        )
    }

    private fun sharpness(g: DoubleArray, w: Int, h: Int): Double {
        var sum = 0.0
        var sumSq = 0.0
        for (y in 0 until h) {
            for (x in 0 until w) {
                val c = g[y * w + x]
                val up = g[reflect101(y - 1, h) * w + x]
                val down = g[reflect101(y + 1, h) * w + x]
                val left = g[y * w + reflect101(x - 1, w)]
                val right = g[y * w + reflect101(x + 1, w)]
                val lap = up + down + left + right - 4 * c
                sum += lap
                sumSq += lap * lap
            }
        }
        val n = (w * h).toDouble()
        val mean = sum / n
        return sumSq / n - mean * mean
    }

    private fun reflect101(i: Int, n: Int): Int = when {
        n == 1 -> 0
        i < 0 -> -i
        i >= n -> 2 * (n - 1) - i
        else -> i
    }
}