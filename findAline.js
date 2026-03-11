const fs = require('fs');

function generateMatrices(n, m) {
    const matrices = [];
    function build(matrix, row, col) {
      if (row === n) {
        const matrixToStore = matrix.map(r => [...r]);
        matrices.push({
          matrix: matrixToStore,
          target: hasHorizontalLine(matrixToStore),
        });
        return;
      }
      
      let newRow = row;
      let newCol = col + 1;
      
      if (newCol === m) {
        ++newRow
        newCol = 0;
      }
      
      matrix[row][col] = 0;
      build(matrix, newRow, newCol);
      
      matrix[row][col] = 1;
      build(matrix, newRow, newCol);
      
    }
    
    function hasHorizontalLine(matrix, hasLine) {
      for (let i = 0; i < matrix.length; i++) {
        if (matrix[i].every(e => e === 1)) return true;
      }
      return false;
    }
    
    const emptyMatrix = Array.from({ length: n }, () => Array(m).fill(0));
    build(emptyMatrix, 0, 0);
    return matrices;
}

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

class FindALine {
    constructor() {    
        // input -> hidden 1
        // w[neuron][input]
        this.w1 = Array.from({ length: 6 }, () =>
            Array.from({ length: 9 }, () => Math.random() * 2 - 1)
          );
        // hidden 1 -> hidden 2
        this.w2 = Array.from({ length: 4 }, () =>
            Array.from({ length: 6 }, () => Math.random() * 2 - 1)
          );
        // hidden 2 -> output
        this.w3 = Array.from({ length: 1 }, () =>
            Array.from({ length: 4 }, () => Math.random() * 2 - 1)
          );

        this.b1 = Array.from({ length: 6 }, () => 0);
        this.b2 = Array.from({ length: 4 }, () => 0);
        this.b3 = 0;

        this.lr = 0.01;
    }

    forward(input) {
        if (input.length !== 9) throw new Error('Invalid input size');
        
        // hidden layer 1
        const z1 = [];
        const a1 = [];

        for (let i = 0; i < 6; i++) {
            let sum = 0;
            for (let j = 0; j < 9; j++) {
                sum += input[j] * this.w1[i][j];
            }
            z1[i] = sum + this.b1[i];
            a1[i] = relu(z1[i]);
        }

        // hidden layer 2
        const z2 = [];
        const a2 = [];

        for (let i = 0; i < 4; i++) {
            let sum = 0;
            for (let j = 0; j < 6; j++) {
                sum += a1[j] * this.w2[i][j];
            }
            z2[i] = sum + this.b2[i];
            a2[i] = relu(z2[i]);
        }

        // output
        let sum = 0;

        for (let i = 0; i < 4; i++) {
            sum += a2[i] * this.w3[0][i];
        }

        const z3 = sum + this.b3;
        const output = sigmoid(z3);

        return {
            output,
            z1, a1,
            z2, a2,
            z3,
        };
    }

    train(matrix, target) {
        const input = matrix.flat();
        const {
            output,
            z1, a1,
            z2, a2,
            z3,
        } = this.forward(input);
        const error = target - output;
        
        const dOut = error * dsigmoid(output);
        
        const dH2 = new Array(4);

        for (let i = 0; i < 4; i++) {
            dH2[i] = dOut * this.w3[0][i] * drelu(z2[i]);
        }

        const dH1 = new Array(6);

        for (let i = 0; i < 6; i++) {
            let sum = 0;
            for (let j = 0; j < 4; j++) {
                sum += dH2[j] * this.w2[j][i];
            }
            dH1[i] = sum * drelu(z1[i]);
        }

        for (let i = 0; i < 4; i++) {
            this.w3[0][i] -= this.lr * dOut * a2[i];
        }
        this.b3 -= this.lr * dOut;

        for (let i = 0; i < 4; i++) {
            for (let j = 0; j < 6; j++) {
                this.w2[i][j] -= this.lr * dH2[i] * a1[j];
            }
            this.b2[i] -= this.lr * dH2[i];
        }

        for (let i = 0; i < 6; i++) {        
            for (let j = 0; j < 9; j++) {
                this.w1[i][j] -= this.lr * dH1[i] * input[j];
            }
            this.b1[i] -= this.lr * dH1[i];
        } 
        return output;      
    }

    save() {
        const saveData = {
            w1: this.w1,
            w2: this.w2,
            w3: this.w3,
            bias: {
                b1: this.b1,
                b2: this.b2,
                b3: this.b3,
            }
        };
        fs.writeFileSync('findALineNetwork.json', JSON.stringify(saveData));
    }

    load() {
        try {
            const data = JSON.parse(fs.readFileSync('network.json'));
            this.w1 = data.w1;
            this.w2 = data.w2;
            this.w3 = data.w3;
            this.b1 = data.bias.b1;
            this.b2 = data.bias.b2;
            this.b3 = data.bias.b3;
            return true;
        } catch {
            return false;
        }
    }
}

const data = generateMatrices(3,3);
const positives = data.filter(d => d.target);
const negatives = data.filter(d => !d.target);
const net = new FindALine();

for (let epoch = 0; epoch < 20000; epoch++) {
    let sample;
    let correct = 0;

    if (Math.random() < 0.5) {
        sample = positives[Math.floor(Math.random()*positives.length)];
    } else {
        sample = negatives[Math.floor(Math.random()*negatives.length)];
    }
    const output = net.train(sample.matrix, sample.target ? 1 : 0);
    const pred = output > 0.5 ? 1 : 0;

    if (pred === (sample.target ? 1 : 0)) {
        correct++;
    }
    console.log('Accuracy: ', correct / data.length);
}

net.save();

console.log(
    net.forward([
    1,1,1,
    0,0,0,
    0,0,0
]).output);