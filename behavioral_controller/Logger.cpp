#include "Logger.h"
#include "config.h"

Logger::Logger():
    cached_pin_(-1),
    cached_value_(0),
    last_sent_ms_(0UL - RAW_INTERVAL_MS)
{}

void Logger::write(const String& data) {
    if (data.length() > 0) {
        if ((data == "S") || (data == "R")) {
            Serial.println(data);
        } else {
            Serial.println("[EVT] " + data);
        }
    }

    Serial.flush();
}

void Logger::write(int data) {
    String output = "[ENC] " + String(data);
    Serial.println(output);

    Serial.flush();
}

void Logger::write(float data) {
    String output = "[ENC] " + String(data, 2);
    Serial.println(output);

    Serial.flush();
}

template <typename T>
static void writeTagged(const __FlashStringHelper* tag, T value) {
    if (Serial.availableForWrite() < 32) return;

    Serial.print(tag);
    Serial.println(value);
}

void Logger::write(const __FlashStringHelper* tag, int value) {
    writeTagged(tag, value);
}

void Logger::write(const __FlashStringHelper* tag, unsigned int value) {
    writeTagged(tag, value);
}

void Logger::write(const __FlashStringHelper* tag, long value) {
    writeTagged(tag, value);
}

void Logger::write(const __FlashStringHelper* tag, unsigned long value) {
    writeTagged(tag, value);
}

void Logger::write(const __FlashStringHelper* tag, double value) {
    writeTagged(tag, value);
}

void Logger::beginLoop() {
    cached_pin_ = -1;
}

int Logger::readAnalog(uint8_t pin) {
    if (cached_pin_ != pin) {
        cached_value_ = analogRead(pin);
        cached_pin_ = pin;
    }

    return cached_value_;
}

void Logger::sendRaw(void (*emit)()) {
    if (!raw_enabled) return;

    const unsigned long now_ms = millis();

    if (now_ms - raw_renewed_ms >= RAW_TIMEOUT_MS) {
        raw_enabled = false;
        return;
    }

    if (now_ms - last_sent_ms_ < RAW_INTERVAL_MS) return;

    last_sent_ms_ = now_ms;
    emit();
}

String Logger::read() {
    if (Serial.available() > 0) {
        String line = Serial.readStringUntil('\n');
        line.trim();

        if (line.length() > 0) {
            return line;
        }
    }
    return "";
}

void Logger::ack() {
    Serial.println("A");
    Serial.flush();
}
