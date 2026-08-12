package com.smarteys.assistant.inference

object CurrencyLabels {
    const val MIN_CLASS_COUNT = 6
    const val MAX_CLASS_COUNT = 7
    const val NON_CURRENCY_LABEL = "非纸币"

    fun parse(lines: Sequence<String>): List<String> {
        val labels = lines.map(String::trim).filter(String::isNotEmpty).toList()
        require(labels.size in MIN_CLASS_COUNT..MAX_CLASS_COUNT) {
            "货币标签数量应为6或7，实际为 ${labels.size}"
        }
        require(labels.distinct().size == labels.size) { "货币标签不能重复" }
        if (labels.size == MAX_CLASS_COUNT) {
            require(NON_CURRENCY_LABEL in labels) { "第七类必须是非纸币" }
        }
        return labels
    }
}
