function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

function dsigmoid(y) {
    return y * (1 - y);
}

function relu(x) {
    return Math.max(0, x);
}

function drelu(x) {
    return x > 0 ? 1 : 0;
}

class XORNetwork {
    constructor() {
        // input -> hidden
        this.w1 = Math.random();
        this.w2 = Math.random();
        this.w3 = Math.random();
        this.w4 = Math.random();
        // hidden 1 -> hidden 2
        this.w5 = Math.random();
        this.w6 = Math.random();
        this.w7 = Math.random();
        this.w8 = Math.random();

        // hidden 2 -> output
        this.w9 = Math.random();
        this.w10 = Math.random();

        this.lr = 0.1;
        
        // hidden layer 1
        this.b1 = Math.random();
        this.b2 = Math.random();

        // hidden layer 2
        this.b3 = Math.random();
        this.b4 = Math.random();

        // output
        this.bOut = Math.random();
    }

    forward(a, b) {
        // hidden 1
        this.z1 = a * this.w1 + b * this.w2 + this.b1;
        this.h1 = relu(this.z1);

        this.z2 = a * this.w3 + b * this.w4 + this.b2;
        this.h2 = relu(this.z2);

        // hidden 2
        this.z3 = this.h1 * this.w5 + this.h2 * this.w6 + this.b3;
        this.h3 = relu(this.z3);

        this.z4 = this.h1 * this.w7 + this.h2 * this.w8 + this.b4;
        this.h4 = relu(this.z4);

        // output sigmoid
        this.zOut = this.h3 * this.w9 + this.h4 * this.w10 + this.bOut;
        this.output = sigmoid(this.zOut);

        return this.output;
    }

    train(a, b, target) {
        const out = this.forward(a, b);
        const error = target - out;

        // output gradient
        const dOut = error * dsigmoid(out);

        // hidden gradient
        const dH3 = dOut * this.w9 * drelu(this.z3);
        const dH4 = dOut * this.w10 * drelu(this.z4);

        const dH1 =
            (dH3 * this.w5 + dH4 * this.w7) *
            drelu(this.z1);

        const dH2 =
            (dH3 * this.w6 + dH4 * this.w8) *
            drelu(this.z2);

        // update hidden -> output
        this.w9 += this.lr * dOut * this.h3;
        this.w10 += this.lr * dOut * this.h4;

         // update input -> hidden
        this.w1 += this.lr * dH1 * a;
        this.w2 += this.lr * dH1 * b;
        this.w3 += this.lr * dH2 * a;
        this.w4 += this.lr * dH2 * b;
        this.w5 += this.lr * dH3 * this.h1;
        this.w6 += this.lr * dH3 * this.h2;
        this.w7 += this.lr * dH4 * this.h1;
        this.w8 += this.lr * dH4 * this.h2;

        // output bias
        this.bOut += this.lr * dOut;

        // hidden layer 2 bias
        this.b3 += this.lr * dH3;
        this.b4 += this.lr * dH4;

        // hidden layer 1 bias
        this.b1 += this.lr * dH1;
        this.b2 += this.lr * dH2;
    }
}

const net = new XORNetwork();

const data = [
  {a:0, b:0, y:0},
  {a:0, b:1, y:1},
  {a:1, b:0, y:1},
  {a:1, b:1, y:0}
];

for (let i = 0; i < 1000; i++) {
    const d = data[Math.floor(Math.random() * 4)];
    net.train(d.a, d.b, d.y);
}

console.log('(0, 0) = ', net.forward(0,0));
console.log('(0, 1) = ', net.forward(0,1));
console.log('(1, 0) = ', net.forward(1,0));
console.log('(1, 1) = ', net.forward(1,1));