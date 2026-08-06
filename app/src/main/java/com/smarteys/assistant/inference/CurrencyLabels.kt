package com.smarteys.assistant.inference

object CurrencyLabels {
    const val EXPECTED_CLASS_COUNT = 6

    fun parse(lines: Sequence<String>): List<String> {
        val labels = lines.map(String::trim).filter(String::isNotEmpty).toList()
        require(labels.size == EXPECTED_CLASS_COUNT) {
            "货币标签数量应为 $EXPECTED_CLASS_COUNT，实际为 ${labels.size}"
        }
        require(labels.distinct().size == labels.size) { "货币标签不能重复" }
        return labels
    }
}
