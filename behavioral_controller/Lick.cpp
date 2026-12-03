#include "Lick.h"

Lick::Lick():
    prev_touched_(false),
    just_touched_(false)
{}

void Lick::init() {
    // initialize analog input
    pinMode(SENSOR_PIN, INPUT);

    // initialize touch state
    prev_touched_ = analogRead(SENSOR_PIN) >= TOUCH_THRESHOLD;
    just_touched_ = false;
}

void Lick::sampleFiltered() {
    // read sensor output
    uint16_t raw = analogRead(SENSOR_PIN);

    // apply hysteresis to determine contact state
    bool now_touched = prev_touched_
        ? (raw >= RELEASE_THRESHOLD)
        : (raw >= TOUCH_THRESHOLD);

    // detect new contact (rising edge)
    just_touched_ = now_touched && !prev_touched_;

    // update previous contact state
    prev_touched_ = now_touched;
}

bool Lick::justTouched() {
    return just_touched_;
}
