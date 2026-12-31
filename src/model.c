/* Inference for Llama-2 Transformer model in pure C, INT8 and INT2 quantized forward passes. */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "model.h"
#include "kernels.h"

// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights

static bool malloc_run_state(RunState* s, Config* p, bool q2)
{
    if (p->n_heads <= 0 || p->seq_len <= 0) return false;
    const int head_size = p->dim / p->n_heads;
    if (head_size <= 0 || head_size % 2) return false;
    const int half_head = head_size / 2;
    if ((size_t)p->seq_len > SIZE_MAX / sizeof(float) / half_head) return false;

    // we calloc instead of malloc to keep valgrind happy
	int kv_dim = head_size * p->n_kv_heads;
	if ((size_t)p->n_layers > SIZE_MAX / sizeof(float) / p->seq_len / kv_dim ||
		(size_t)p->n_heads > SIZE_MAX / sizeof(float) / p->seq_len)
		return false;
	size_t cache_count = (size_t)p->n_layers * p->seq_len * kv_dim;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
	if (!q2)
	{
		s->xq = (QuantizedTensor) { .q = calloc(p->dim, sizeof(int8_t)), .s = calloc(p->dim, sizeof(float)) };
		s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim, sizeof(float)) };
		if (!s->xq.q || !s->xq.s || !s->hq.q || !s->hq.s) return false;
	}
    s->q = calloc(p->dim, sizeof(float));
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->key_cache = calloc(cache_count, sizeof(float));
    s->value_cache = calloc(cache_count, sizeof(float));

    const size_t rope_bytes = (size_t)p->seq_len * half_head * sizeof(float);
    s->rope_cos = malloc(rope_bytes);
    s->rope_sin = malloc(rope_bytes);

    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->k || !s->v || !s->att || !s->logits || !s->key_cache
     || !s->value_cache
     || !s->rope_cos || !s->rope_sin) {
        return false;
    }
    // Precompute each RoPE frequency once for all positions.
    for (int i = 0; i < half_head; i++) {
        const float freq = 1.0f / powf(10000.0f, (2 * i) / (float)head_size);
        for (int pos = 0; pos < p->seq_len; pos++) {
            const float angle = pos * freq;
            const size_t offset = (size_t)pos * half_head + i;
            s->rope_cos[offset] = cosf(angle);
            s->rope_sin[offset] = sinf(angle);
        }
    }
    return true;
}

static void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);

    free(s->rope_cos);
    free(s->rope_sin);
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
static QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    void *p = *ptr;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    if (!res) return NULL;
    for(int i=0; i<n; i++) {
        /* map quantized int8 values*/
        res[i].q = (int8_t*)p;
        p = (int8_t*)p + size_each;
        /* map scale factors */
        res[i].s = (float*)p;
        p = (float*)p + size_each / GS;
    }
    *ptr = p; // advance ptr to current position
    return res;
}

static Q2Tensor *init_q2_tensors(uint8_t **ptr, int count, int rows, int cols)
{
	Q2Tensor *tensors = calloc(count, sizeof(*tensors));
	if (!tensors) return NULL;

	size_t weight_bytes = (size_t)rows * (cols / 4);
	size_t metadata_bytes = (size_t)rows * sizeof(Q2RowMetadata);
	for (int i = 0; i < count; i++)
	{
		tensors[i].q = *ptr;
		*ptr += weight_bytes;
		tensors[i].metadata = (Q2RowMetadata *)*ptr;
		*ptr += metadata_bytes;
	}
	return tensors;
}

static bool memory_map_weights(Transformer *t, uint32_t shared_classifier, size_t bytes)
{
	TransformerWeights *w = &t->weights;
	Config *p = &t->config;
	int dim = p->dim, hidden = p->hidden_dim, layers = p->n_layers;
	int head_size = dim / p->n_heads;
	size_t norm_count = (size_t)layers * dim;
	w->rms_att_weight = (float *)t->data;
	w->rms_ffn_weight = w->rms_att_weight + norm_count;
	w->rms_final_weight = w->rms_ffn_weight + norm_count;
	void *ptr = w->rms_final_weight + dim;

	if (t->version == 3)
	{
		int kv = head_size * p->n_kv_heads;
		uint8_t *pos = ptr;
		// Shared INT8 embedding with one scale per row. Keep it compressed.
		w->q_tokens = calloc(1, sizeof(*w->q_tokens));
		if (!w->q_tokens) return false;
		w->wcls = w->q_tokens;
		w->q_tokens->q = (int8_t *)pos;
		pos += (size_t)p->vocab_size * dim;
		w->q_tokens->s = (float *)pos;
		pos += (size_t)p->vocab_size * sizeof(float);

		w->q2_wq = init_q2_tensors(&pos, layers, dim, dim);
		w->q2_wk = init_q2_tensors(&pos, layers, kv, dim);
		w->q2_wv = init_q2_tensors(&pos, layers, kv, dim);
		w->q2_wo = init_q2_tensors(&pos, layers, dim, dim);
		w->q2_w1 = init_q2_tensors(&pos, layers, hidden, dim);
		w->q2_w2 = init_q2_tensors(&pos, layers, dim, hidden);
		w->q2_w3 = init_q2_tensors(&pos, layers, hidden, dim);
		return w->q2_wq && w->q2_wk && w->q2_wv && w->q2_wo &&
			w->q2_w1 && w->q2_w2 && w->q2_w3 && pos == t->data + bytes;
	}

    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
    // dequantize token embedding table
    w->token_embedding_table = malloc(p->vocab_size * p->dim * sizeof(float));
    if (!w->q_tokens || !w->token_embedding_table) return false;
    dequantize(w->q_tokens, w->token_embedding_table, p->vocab_size * p->dim);

    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * head_size) * p->dim);

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
    return w->wq && w->wk && w->wv && w->wo && w->w1 && w->w2 && w->w3 && w->wcls;
}

// Check the layout before mapping pointers into the SD card data.
static bool valid_layout_v2(Config *p, uint8_t shared, long bytes)
{
	if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 ||
		p->n_heads <= 0 || p->n_kv_heads <= 0 || p->vocab_size < 259 ||
		p->seq_len <= 0 || shared > 1 || GS <= 0 ||
		p->dim % GS || p->hidden_dim % GS || p->dim % p->n_heads ||
		p->n_heads % p->n_kv_heads || (p->dim / p->n_heads) % 2)
		return false;

	uint64_t dim = p->dim, layers = p->n_layers;
	uint64_t kv = dim / p->n_heads * p->n_kv_heads;
	uint64_t rows = 2 * dim + 2 * kv + 3ULL * p->hidden_dim;
	if (rows * layers > (uint64_t)bytes / dim ||
		kv * layers > SIZE_MAX / sizeof(float) / p->seq_len ||
		dim * p->vocab_size > SIZE_MAX / sizeof(float))
		return false;
	uint64_t count = dim * (rows * layers + (2 - shared) * (uint64_t)p->vocab_size);
	uint64_t norms = (2 * layers + 1) * dim;
	return bytes >= 256 + count + (norms + count / GS) * sizeof(float);
}

static bool valid_layout_v3(Config *p, uint32_t shared, uint64_t bytes)
{
	if (p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 ||
		p->n_heads <= 0 || p->n_kv_heads <= 0 || p->vocab_size <= 0 ||
		p->seq_len <= 0 || shared != 1 || p->dim % 4 || p->hidden_dim % 4 ||
		p->dim % p->n_heads || p->n_heads % p->n_kv_heads ||
		(p->dim / p->n_heads) % 2)
		return false;

	uint64_t dim = p->dim, hidden = p->hidden_dim, layers = p->n_layers;
	uint64_t kv = dim / p->n_heads * p->n_kv_heads;
	// Even row counts and widths divisible by four keep BF16 pairs aligned.
	// Divide before multiplying so each term fits even for 32-bit INT_MAX.
	uint64_t packed = (dim / 4) * (2 * dim + 2 * kv + 3 * hidden);
	uint64_t rows = 3 * dim + 2 * kv + 2 * hidden;
	uint64_t per_layer = 2 * dim * sizeof(float) + packed + rows * sizeof(Q2RowMetadata);
	uint64_t fixed = 256 + dim * sizeof(float) + p->vocab_size * (dim + sizeof(float));
	if (fixed > bytes || layers > (bytes - fixed) / per_layer)
		return false;
	return fixed + layers * per_layer == bytes;
}

static bool valid_layout(Config *p, uint32_t shared, long bytes, uint32_t version)
{
	if (version == 2) return valid_layout_v2(p, shared, bytes);
	if (version == 3) return valid_layout_v3(p, shared, bytes);
	return false;
}

static bool read_checkpoint(Transformer *t, const char *checkpoint)
{
	FILE *file = fopen(checkpoint, "rb");
	if (!file)
	{
		printf("Cannot open %s\n", checkpoint);
		return false;
	}

	uint8_t header[256];
	uint32_t magic, version, shared_classifier;
	long size;
	Config *config = &t->config;

	// Read header
	if (fseek(file, 0, SEEK_END) ||
		(size = ftell(file)) < 256 ||
		fseek(file, 0, SEEK_SET) ||
		fread(header, 1, 256, file) != 256)
		goto fail;

	// Parse common fields
	memcpy(&magic, header, 4);
	memcpy(&version, header + 4, 4);
	memcpy(config, header + 8, sizeof(Config));

	if (magic != 0x616b3432 || (version != 2 && version != 3))
		goto fail;

	// Parse version-specific fields
	if (version == 2)
	{
		shared_classifier = header[36];
		memcpy(&GS, header + 37, 4);
	}
	else
	{
		memcpy(&shared_classifier, header + 36, 4);
	}

	// Validate layout
	if (shared_classifier > 1 ||
		!valid_layout(config, shared_classifier, size, version))
		goto fail;

	size_t bytes = (size_t)size - sizeof(header);
	t->data = malloc(bytes);
	if (!t->data || fread(t->data, 1, bytes, file) != bytes)
		goto fail;

	t->version = version;
	if (!memory_map_weights(t, shared_classifier, bytes))
		goto fail;
	fclose(file);
	return true;

fail:
	printf("Failed to load checkpoint.\n");
	fclose(file);
	return false;
}

bool build_transformer(Transformer *t, char *checkpoint_path)
{
	*t = (Transformer){0};
	if (!read_checkpoint(t, checkpoint_path))
		goto fail;
	if (t->version == 3 && t->config.seq_len > MAX_CONTEXT)
		t->config.seq_len = MAX_CONTEXT;
	if (!malloc_run_state(&t->state, &t->config, t->version == 3))
		goto fail;
	return true;

fail:
	free_transformer(t);
	return false;
}

void free_transformer(Transformer* t)
{
	// free QuantizedTensors
	if(t->weights.wcls != t->weights.q_tokens) { free(t->weights.wcls); }
	free(t->weights.q_tokens);
	free(t->weights.token_embedding_table);
	free(t->weights.wq);
	free(t->weights.wk);
	free(t->weights.wv);
	free(t->weights.wo);
	free(t->weights.w1);
	free(t->weights.w2);
	free(t->weights.w3);
	free(t->weights.q2_wq);
	free(t->weights.q2_wk);
	free(t->weights.q2_wv);
	free(t->weights.q2_wo);
	free(t->weights.q2_w1);
	free(t->weights.q2_w2);
	free(t->weights.q2_w3);
	free(t->data);
	// free the RunState buffers
	free_run_state(&t->state);
	*t = (Transformer){0};
}

float* forward(Transformer* transformer, int token, int pos) {

    // Convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;

	const bool q2 = transformer->version == 3;
	if (pos < 0 || pos >= p->seq_len || token < 0 || token >= p->vocab_size) return NULL;

    float* x = s->x;

    const int dim = p->dim;
    const int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    const int kv_mul = p->n_heads / p->n_kv_heads;
    const int hidden_dim = p->hidden_dim;
    const int head_size = dim / p->n_heads;
    const int half_head = head_size / 2;

    // Precompute attention normalization denominator
    const float att_scale = sqrtf((float)head_size);

    // Copy the token embedding into x
	if (q2)
		embedding_lookup(x, w->q_tokens, token, dim);
	else
		memcpy(x, w->token_embedding_table + token * dim, dim * sizeof(float));

    const float* rope_cos = s->rope_cos + (size_t)pos * half_head;
    const float* rope_sin = s->rope_sin + (size_t)pos * half_head;

    // Forward all transformer layers
    for (int l = 0; l < p->n_layers; l++) {

        // Attention RMSNorm
        rmsnorm(
            s->xb,
            x,
            w->rms_att_weight + l * dim,
            dim
        );

        // QKV matrix multiplications
		if (q2)
		{
			matmul_q2(s->q, s->xb, w->q2_wq + l, dim, dim);
			matmul_q2(s->k, s->xb, w->q2_wk + l, dim, kv_dim);
			matmul_q2(s->v, s->xb, w->q2_wv + l, dim, kv_dim);
		}
		else
		{
			quantize(&s->xq, s->xb, dim);
			matmul(s->q, &s->xq, w->wq + l, dim, dim);
			matmul(s->k, &s->xq, w->wk + l, dim, kv_dim);
			matmul(s->v, &s->xq, w->wv + l, dim, kv_dim);
		}

        // ------------------------------------------------
        // Optimized RoPE positional encoding
        // ------------------------------------------------

        // Rotate query heads
        for (int h = 0; h < p->n_heads; h++) {

            float* q = s->q + h * head_size;

            for (int i = 0; i < half_head; i++) {

                const float fcr = rope_cos[i];
                const float fci = rope_sin[i];

                const float q0 = q[0];
                const float q1 = q[1];

                q[0] = q0 * fcr - q1 * fci;
                q[1] = q0 * fci + q1 * fcr;

                q += 2;
            }
        }

        // Rotate key heads
        for (int h = 0; h < p->n_kv_heads; h++) {

            float* k = s->k + h * head_size;

            for (int i = 0; i < half_head; i++) {

                const float fcr = rope_cos[i];
                const float fci = rope_sin[i];

                const float k0 = k[0];
                const float k1 = k[1];

                k[0] = k0 * fcr - k1 * fci;
                k[1] = k0 * fci + k1 * fcr;

                k += 2;
            }
        }

        // ------------------------------------------------
        // KV cache
        // ------------------------------------------------

        const int loff = l * p->seq_len * kv_dim;

        float* key_cache_layer = s->key_cache + loff;
        float* value_cache_layer = s->value_cache + loff;

        float* key_cache_row = key_cache_layer + pos * kv_dim;
        float* value_cache_row = value_cache_layer + pos * kv_dim;

        memcpy(
            key_cache_row,
            s->k,
            kv_dim * sizeof(float)
        );

        memcpy(
            value_cache_row,
            s->v,
            kv_dim * sizeof(float)
        );

        // ------------------------------------------------
        // Multi-head attention
        // ------------------------------------------------

        for (int h = 0; h < p->n_heads; h++) {

            // Query vector for this head
            const float* q = s->q + h * head_size;

            // Attention scores
            float* att = s->att + h * p->seq_len;

            // Calculate shared KV head offset once
            const int kv_offset = (h / kv_mul) * head_size;

            const float* key_head =
                key_cache_layer + kv_offset;

            const float* value_head =
                value_cache_layer + kv_offset;

            // Calculate attention scores
            for (int t = 0; t <= pos; t++) {

                const float* k = key_head + t * kv_dim;

                float score = 0.0f;

                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }

                att[t] = score / att_scale;
            }

            // Normalize attention scores
            softmax(att, pos + 1);

            // Weighted sum of values
            float* xb = s->xb + h * head_size;

            memset(xb, 0, head_size * sizeof(float));

            for (int t = 0; t <= pos; t++) {

                const float* v = value_head + t * kv_dim;

                const float a = att[t];

                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }

        // ------------------------------------------------
        // Attention output projection
        // ------------------------------------------------

		if (q2)
		{
			matmul_q2(s->xb2, s->xb, w->q2_wo + l, dim, dim);
		}
		else
		{
			quantize(&s->xq, s->xb, dim);
			matmul(s->xb2, &s->xq, w->wo + l, dim, dim);
		}

        // Residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        // ------------------------------------------------
        // Feed-forward network
        // ------------------------------------------------

        // FFN RMSNorm
        rmsnorm(
            s->xb,
            x,
            w->rms_ffn_weight + l * dim,
            dim
        );

        // Gate and up projections
		if (q2)
		{
			matmul_q2(s->hb, s->xb, w->q2_w1 + l, dim, hidden_dim);
			matmul_q2(s->hb2, s->xb, w->q2_w3 + l, dim, hidden_dim);
		}
		else
		{
			quantize(&s->xq, s->xb, dim);
			matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
			matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);
		}

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {

            float val = s->hb[i];

            // SiLU activation
            val *= 1.0f / (1.0f + expf(-val));

            // Elementwise multiplication
            val *= s->hb2[i];

            s->hb[i] = val;
        }

        // FFN down projection
		if (q2)
		{
			matmul_q2(s->xb, s->hb, w->q2_w2 + l, hidden_dim, dim);
		}
		else
		{
			quantize(&s->hq, s->hb, hidden_dim);
			matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);
		}

        // Residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    // ------------------------------------------------
    // Final normalization and classifier
    // ------------------------------------------------

    rmsnorm(x, x, w->rms_final_weight, dim);

	if (q2)
	{
		matmul_q8_row(s->logits, x, w->wcls, dim, p->vocab_size);
	}
	else
	{
		quantize(&s->xq, x, dim);
		matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
	}

    return s->logits;
}

static int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

bool build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = calloc(vocab_size, sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    if (!t->vocab || !t->vocab_scores) return false;
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) return false;
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1 ||
        !t->max_token_length || t->max_token_length > (UINT32_MAX-3)/2) goto fail;
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1 ||
            fread(&len, sizeof(int), 1, file) != 1 ||
            len <= 0 || (unsigned)len > t->max_token_length) goto fail;
        t->vocab[i] = malloc(len + 1);
        if (!t->vocab[i] || fread(t->vocab[i], len, 1, file) != 1) goto fail;
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
    return true;
fail:
    fclose(file);
    return false;
}

void free_tokenizer(Tokenizer* t) {
    if (t->vocab) for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

static int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

bool encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (!text) return false;

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        if (!t->sorted_vocab) return false;
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    if (!str_buffer) return false;
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix < 0) { free(str_buffer); return false; }
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
    return true;
}

static int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

static int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

static int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

static int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

bool build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
    return sampler->probindex != NULL;
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

static unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
static float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}
