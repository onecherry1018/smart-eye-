package com.smarteys.assistant.inference

import org.junit.Assert.assertEquals
import org.junit.Test

class TrafficLightSpeechTest {
    @Test fun modelClassIdsMapToCorrectColours() {
        assertEquals(TrafficLightDetector.LightState.RED, TrafficLightDetector.lightStateForClassId(0))
        assertEquals(TrafficLightDetector.LightState.GREEN, TrafficLightDetector.lightStateForClassId(1))
        assertEquals(TrafficLightDetector.LightState.YELLOW, TrafficLightDetector.lightStateForClassId(2))
        assertEquals(TrafficLightDetector.LightState.UNKNOWN, TrafficLightDetector.lightStateForClassId(99))
    }

    @Test fun redLightPreventsPassage() {
        assertEquals(
            "红灯，请勿通行",
            TrafficLightDetector.speechTextFor(TrafficLightDetector.LightState.RED)
        )
    }

    @Test fun greenLightAllowsPassage() {
        assertEquals(
            "检测到绿灯，请确认是行人信号并确认路口安全后通行",
            TrafficLightDetector.speechTextFor(TrafficLightDetector.LightState.GREEN)
        )
    }

    @Test fun uncertainStatesRemainConservative() {
        assertEquals(
            "黄灯，请注意，暂勿通行",
            TrafficLightDetector.speechTextFor(TrafficLightDetector.LightState.YELLOW)
        )
        assertEquals(
            "无法确定信号灯状态，请勿通行",
            TrafficLightDetector.speechTextFor(TrafficLightDetector.LightState.UNKNOWN)
        )
    }
}
