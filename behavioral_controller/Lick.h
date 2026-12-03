#ifndef LICK_H
#define LICK_H

#include <Arduino.h>

class Lick {
    public:
        Lick();

        void init();
        void sampleFiltered();
        bool justTouched();

    private:
        static constexpr uint8_t SENSOR_PIN = A1;
        static constexpr uint16_t TOUCH_THRESHOLD = 250;
        static constexpr uint16_t RELEASE_THRESHOLD = 200;

        bool prev_touched_;
        bool just_touched_;
};

#endif
