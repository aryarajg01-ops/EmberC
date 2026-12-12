CFLAGS = -O3 -std=c11 -Wall -Wextra -pedantic
LDLIBS = -lm

ember: ember.c
	$(CC) $(CFLAGS) ember.c -o ember $(LDLIBS)

.PHONY: test demo
test: test.c ember.c
	$(CC) $(CFLAGS) test.c -o check $(LDLIBS)
	./check

demo: ember
	./ember train corpus.txt 30000
	./ember sample "the moon rises over the " 140 0.65
