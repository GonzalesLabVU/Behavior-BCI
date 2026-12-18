#include "Lick.h"
#include "Logger.h"

extern Logger logger;

Lick::Lick():
    touch_threshold_(0),
    release_threshold_(0),
    prev_touched_(false),
    just_touched_(false)
{}

void Lick::init(uint16_t touch_threshold, uint16_t release_threshold) {
    touch_threshold_ = touch_threshold;
    release_threshold_ = release_threshold;

    // initialize analog input
    pinMode(SENSOR_PIN, INPUT);

    // initialize touch state
    prev_touched_ = analogRead(SENSOR_PIN) >= touch_threshold_;
    just_touched_ = false;
}

int Lick::raw() {
    return logger.readAnalog(SENSOR_PIN);
}

void Lick::sample() {
    // share this iteration's ADC reading with the optional monitor
    uint16_t raw = this->raw();

    // apply hysteresis to determine contact state
    bool now_touched = prev_touched_
        ? (raw >= release_threshold_)
        : (raw >= touch_threshold_);

    // detect new contact (rising edge)
    just_touched_ = now_touched && !prev_touched_;

    // update previous contact state
    prev_touched_ = now_touched;
}

bool Lick::justTouched() {
    return just_touched_;
}
