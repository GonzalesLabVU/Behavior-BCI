#ifndef LOGGER_H
#define LOGGER_H

#include <Arduino.h>

class Logger {
    public:
        Logger();

        void write(const String& data);
        void write(int data);
        void write(float data);
        void write(const __FlashStringHelper* tag, int value);
        void write(const __FlashStringHelper* tag, unsigned int value);
        void write(const __FlashStringHelper* tag, long value);
        void write(const __FlashStringHelper* tag, unsigned long value);
        void write(const __FlashStringHelper* tag, double value);
        void beginLoop();
        int readAnalog(uint8_t pin);
        void sendRaw(void (*emit)());
        String read();
        void ack();

    private:
        int cached_pin_;
        int cached_value_;
        unsigned long last_sent_ms_;
};

#endif
