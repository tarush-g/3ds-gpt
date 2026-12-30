#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <3ds.h>
#include <string.h>

#include "model.h"
#include "benchmark.h"

static void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

static bool generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    if (!prompt_tokens || !encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens)
        || num_prompt_tokens < 1) {
        printf("Prompt encoding or allocation failed.\n");
        free(prompt_tokens);
        return true;
    }

    u64 start = 0;
    int generated = 0;
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    while (pos < steps) {
        hidScanInput();
        if (!aptMainLoop() || (hidKeysDown() & KEY_START)) {
            free(prompt_tokens);
            return false;
        }
        // The last prompt token predicts the first generated token.
        if (pos == num_prompt_tokens - 1) start = osGetTime();

        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);

        // advance the state state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
            generated++;
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        // print the token as string, decode it with the Tokenizer object
        char* piece = decode(tokenizer, token, next);
        safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
        fflush(stdout);
        token = next;

    }
    report_benchmark(start, generated);
    free(prompt_tokens);
    return true;
}

static void new3ds_functionality() {
    bool isNew3DS = false;
    APT_CheckNew3DS(&isNew3DS);

    if (isNew3DS) {
        osSetSpeedupEnable(true);
    }
}

#define MODEL_DIR "sdmc:/3ds/3ds-gpt/"

int main(int argc, char* argv[])
{
    new3ds_functionality();
	gfxInitDefault();
	consoleInit(GFX_TOP, NULL);

	Transformer transformer = {0};
	Tokenizer tokenizer = {0};
	Sampler sampler = {0};
	printf("Hello, world!\nSTART to exit. Loading model...\n");
	bool ready = false;
	int *vocabSize = &transformer.config.vocab_size;
	if (!build_transformer(&transformer, MODEL_DIR "stories260K-q8-g4.bin"))
		printf("Model load or allocation failed.\n");
	else if (!build_tokenizer(&tokenizer, MODEL_DIR "tok512.bin", *vocabSize))
		printf("tok512.bin load or allocation failed.\n");
	else if (!build_sampler(&sampler, *vocabSize, 0.0f, 0.9f, 42))
		printf("Sampler allocation failed.\n");
	else {
		ready = true;
		printf("A to generate.\n");
	}

	int steps = transformer.config.seq_len < 64 ? transformer.config.seq_len : 64;
	// Main loop
	while (aptMainLoop())
	{
		gspWaitForVBlank();
		gfxSwapBuffers();
		hidScanInput();

		u32 kDown = hidKeysDown();
		if (kDown & KEY_START)
			break; // break in order to return to hbmenu
		if (ready && (kDown & KEY_A))
		{
			consoleClear();
			if (!generate(&transformer, &tokenizer, &sampler, "Once upon a time", steps))
				break;
			printf("A to generate again. START to exit.\n");
		}
	}

	free_sampler(&sampler);
	free_tokenizer(&tokenizer);
	free_transformer(&transformer);
	gfxExit();
	return 0;
}
