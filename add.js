class SimpleNeuron {
    constructor() {
        this.w1 = Math.random();
        this.w2 = Math.random();
        this.bias = Math.random();
        this.lr = 0.0001; // learning rate
    }

    forward(a, b) {
        return this.w1 * a + this.w2 * b + this.bias;
    }

    train(a, b, target) {
        const prediction = this.forward(a, b, target);
        const error = prediction - target;

        const dw1 = error * a;
        const dw2 = error * b;
        const db = error;

        this.w1 -= this.lr * dw1;
        this.w2 -= this.lr * dw2;
        this.bias -= this.lr * db;

        return error ** 2;
    }
}


const neuron = new SimpleNeuron();

for(let epoch = 0; epoch < 9000; epoch++) {
    const a = Math.random() * 100;
    const b = Math.random() * 100;
    const target = a + b;
    const loss = neuron.train(a, b, target);

    if (epoch % 1000 === 0) {
        console.log('Loss: ', loss);
    }
}

console.log('10 + 20 = ', neuron.forward(10, 20));
console.log('1 + 2 = ', neuron.forward(1, 2));
console.log('44 + 38 = ', neuron.forward(44, 38));
