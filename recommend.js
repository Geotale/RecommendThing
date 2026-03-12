const network = new MyNetwork();
const loss = new BCEWithLogitsPairLoss();

const batch_size = 32;
const lr = 0.0001;

function train_network(pairs) {
    let avg_loss = 0;
    let loss_count = 0;

    for (let k = 0; k < Math.max(1, Math.round(1024 / pairs.length)); k++) {
        for (let j = 0; j < Math.floor(pairs.length / batch_size); j++) {
            network.clear_grad();
            for (let l = 0; l < batch_size; l++) {
                // `col0` should be the better one
                let col0 = pairs[batch_size * j + l][0];
                let col1 = pairs[batch_size * j + l][1];

                const rate0 = network.forwards(col0, true)[0];
                const rate1 = network.forwards(col1, true)[0];

                const cur_loss = loss.forwards(rate0, rate1);
                avg_loss += cur_loss;
                loss_count++;

                const [grad_better, grad_worse] = loss.backwards(rate0, rate1);

                network.forwards(col0, false);
                network.backwards(grad_better);

                network.forwards(col1, false);
                network.backwards(grad_worse);
            }
            network.step(lr);
        }

        // The remainder from the batch
        network.clear_grad();
        for (let j = 0; j < pairs.length % batch_size; j++) {
            const col0 = pairs.at(-j - 1)[0];
            const col1 = pairs.at(-j - 1)[1];

            const rate0 = network.forwards(col0, true)[0];
            const rate1 = network.forwards(col1, true)[0];

            const cur_loss = loss.forwards(rate0, rate1);
            avg_loss += cur_loss;
            loss_count++;

            const [grad_better, grad_worse] = loss.backwards(rate0, rate1);

            network.forwards(col0, false);
            network.backwards(grad_better);

            network.forwards(col1, false);
            network.backwards(grad_worse);
        }
        network.step(lr);
    }

    return avg_loss / loss_count;
}
