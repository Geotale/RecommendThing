function glorot_init(num_in, num_out, total_weights) {
	const rand_scale = Math.sqrt(6.0 / (num_in + num_out));

	const weights = [];
	for (let i = 0; i < total_weights; i++) {
		weights.push(rand_scale * (2.0 * Math.random() - 1.0));
	}

	return weights;
}

function box_muller(avg, variance) {
	const scale = Math.sqrt(-2 * variance * Math.log(Math.random()));
	const angle = (2.0 * Math.PI) * Math.random();

	return [
		avg + scale * Math.cos(angle),
		avg + scale * Math.sin(angle),
	];
}

function he_init(num_in, num_out, total_weights) {
	const weights = [];
	for (let i = 0; i < (total_weights >>> 1); i++) {
		weights.push(...box_muller(0, 2 / num_in));
	}

	if ((total_weights & 1) !== 0) {
		weights.push(box_muller(0, 2 / num_in)[0]);
	}

	return weights;
}

class MSE {
	constructor () {}

	forwards (got, want) {
		console.assert(got.length === want.length);

		let err = 0.0;
		for (let i = 0; i < got.length; i++) {
			// Compute the squared error
			const diff = want[i] - got[i];
			err += diff * diff;
		}

		// Take the mean!
		return err / got.length;
	}

	backwards (got, want) {
		console.assert(got.length === want.length);

		const scale = 2.0 / got.length;
		const grad = [];

		for (let i = 0; i < got.length; i++) {
			// Positive: Was too big
			// Negative: Was too small
			grad.push(scale * (got[i] - want[i]));
		}

		return grad;
	}
}

class BCEWithLogitsPairLoss {
	constructor () {}

	forwards (better, worse) {
		// This is technically BCEWithLogitsLoss, with weight = 1, x = [worse - better], y = [1]
		return Math.log(1 + Math.exp(worse - better));
	}

	backwards (better, worse) {
		const value = 1 / (1 + Math.exp(better - worse));

		return [
			// Better's loss will be lower as `better` is greater
			[-value],
			// Worse's loss will be higher as `worse` is greater
			[value],
		];
	}
}

class SigmoidLayer {
	constructor (num_in) {
		this.outputs = new Array(num_in).fill(0.0);
	}

	forwards (inputs, no_grad = false) {
		if (no_grad) {
			const outputs = [];
			for (let i = 0; i < inputs.length; i++) {
				outputs.push(1.0 / (1.0 + Math.exp(-inputs[i])));
			}

			return outputs;
		} else {
			for (let i = 0; i < inputs.length; i++) {
				this.outputs[i] = 1.0 / (1.0 + Math.exp(-inputs[i]));
			}

			return this.outputs;
		}
	}

	backwards (in_grad) {
		const grad = [];

		for (let i = 0; i < this.outputs.length; i++) {
			grad.push(in_grad[i] * (this.outputs[i] * (1.0 - this.outputs[i])));
		}

		return grad;
	}
}

class TanhLayer {
	constructor (num_in) {
		this.outputs = new Array(num_in).fill(0.0);
	}

	forwards (inputs, no_grad = false) {
		if (no_grad) {
			const outputs = [];
			for (let i = 0; i < inputs.length; i++) {
				outputs.push(Math.tanh(inputs[i]));
			}

			return outputs;
		} else {
			for (let i = 0; i < inputs.length; i++) {
				this.outputs[i] = Math.tanh(inputs[i]);
			}

			return this.outputs;
		}
	}

	backwards (in_grad) {
		const grad = [];

		for (let i = 0; i < this.outputs.length; i++) {
			grad.push(in_grad[i] * (1.0 - this.outputs[i] * this.outputs[i]));
		}

		return grad;
	}
}

class SiLULayer {
	constructor (num_in) {
		this.inputs = new Array(num_in).fill(0.0);
		this.sigmoid = new Array(num_in).fill(0.0);
	}

	forwards (inputs, no_grad = false) {
		if (!no_grad) {
			this.inputs = Array.from(inputs);
		}
		const outputs = [];

		for (let i = 0; i < inputs.length; i++) {
			const sigmoid = 1.0 / (1.0 + Math.exp(-inputs[i]));
			if (!no_grad) {
				this.sigmoid[i] = sigmoid;
			}

			outputs.push(inputs[i] * sigmoid);
		}

		return outputs;
	}

	backwards (in_grad) {
		const grad = [];

		for (let i = 0; i < this.sigmoid.length; i++) {
			grad.push(
				in_grad[i] * (this.sigmoid[i] * (1.0 + this.inputs[i] * (1.0 - this.sigmoid[i]))),
			);
		}

		return grad;
	}
}

class FeedForwardLayer {
	constructor (num_in, num_out, has_bias, init_fn = box_muller) {
		const total_weights = (num_in + has_bias) * num_out;
		const weights = init_fn(num_in, num_out, total_weights);
		const inputs = new Array(total_weights).fill(0.0);
		const grad = new Array(total_weights).fill(0.0);

		this.num_in = num_in;
		this.num_out = num_out;
		this.has_bias = has_bias;

		this.inputs = inputs;
		this.weights = weights;
		this.grad = grad;
	}

	forwards (inputs, no_grad = false) {
		const outputs = [];
		if (!no_grad) {
			this.inputs = Array.from(inputs);
		}

		let weight_idx = 0;
		for (let _out_idx = 0; _out_idx < this.num_out; _out_idx++) {
			let sum = 0;
			if (this.has_bias) {
				// Add the bias!
				weight_idx += 1;
				sum = this.weights[weight_idx - 1];
			}

			for (let in_idx = 0; in_idx < this.num_in; in_idx++) {
				sum += inputs[in_idx] * this.weights[weight_idx];
				weight_idx += 1;
			}

			outputs.push(sum);
		}

		return outputs;
	}

	backwards (in_grad) {
		const passed_grad = new Array(this.num_in).fill(0.0);

		let weight_idx = 0;
		for (let out_idx = 0; out_idx < this.num_out; out_idx++) {
			if (this.has_bias) {
				// Bias!
				this.grad[weight_idx] += in_grad[out_idx];
				weight_idx += 1;
			}

			for (let in_idx = 0; in_idx < this.num_in; in_idx++) {
				// Add the current gradient
				this.grad[weight_idx] += in_grad[out_idx] * this.inputs[in_idx];
				// And compute the gradient to be passed!
				passed_grad[in_idx] += in_grad[out_idx] * this.weights[weight_idx];
				weight_idx += 1;
			}
		}

		return passed_grad;
	}

	clear_grad () {
		this.grad.fill(0.0);
	}

	step (lr) {
		for (let i = 0; i < this.weights.length; i++) {
			this.weights[i] -= this.grad[i] * lr;
		}
	}
}


////////////////////////////////////////////////////////////////////////////////////////////////


class MyNetwork {
	constructor () {
		const hidden_size = 20;
		this.in_layer = new FeedForwardLayer(3, hidden_size, true, he_init);
		this.silu1 = new SiLULayer(hidden_size);
		this.hidden_layer = new FeedForwardLayer(hidden_size, hidden_size, true, he_init);
		this.silu2 = new SiLULayer(hidden_size);
		this.hidden_layer2 = new FeedForwardLayer(hidden_size, hidden_size, true, he_init);
		this.silu3 = new SiLULayer(hidden_size);
		this.out_layer = new FeedForwardLayer(hidden_size, 1, true, he_init);
		// this.silu4 = new SiLULayer(1);
	}

	forwards (inputs, no_grad = false) {
		const x0 = this.in_layer.forwards(inputs, no_grad);
		const x1 = this.silu1.forwards(x0, no_grad);
		const x2 = this.hidden_layer.forwards(x1, no_grad);
		const x3 = this.silu2.forwards(x2, no_grad);
		const x4 = this.hidden_layer2.forwards(x3, no_grad);
		const x5 = this.silu3.forwards(x4, no_grad);
		const x6 = this.out_layer.forwards(x5, no_grad);
		// const x7 = this.silu4.forwards(x6, no_grad);

		return x6;
	}

	backwards (grad) {
		// const grad7 = this.silu4.backwards(grad);
		const grad6 = this.out_layer.backwards(grad);
		const grad5 = this.silu3.backwards(grad6);
		const grad4 = this.hidden_layer2.backwards(grad5);
		const grad3 = this.silu2.backwards(grad4);
		const grad2 = this.hidden_layer.backwards(grad3);
		const grad1 = this.silu1.backwards(grad2);
		const grad0 = this.in_layer.backwards(grad1);

		return grad0;
	}

	clear_grad () {
		this.in_layer.clear_grad();
		this.hidden_layer.clear_grad();
		this.out_layer.clear_grad();
	}

	step (lr) {
		this.in_layer.step(lr);
		this.hidden_layer.step(lr);
		this.out_layer.step(lr);
	}
}
