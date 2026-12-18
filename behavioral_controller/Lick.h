#ifndef LICK_H
#define LICK_H

#include <Arduino.h>

class Lick {
    public:
        Lick();

        void init(uint16_t touch_threshold, uint16_t release_threshold);
        int raw();
        void sample();
        bool justTouched();

    private:
        static constexpr uint8_t SENSOR_PIN = A1;

        uint16_t touch_threshold_;
        uint16_t release_threshold_;

        bool prev_touched_;
        bool just_touched_;
};

#endif
