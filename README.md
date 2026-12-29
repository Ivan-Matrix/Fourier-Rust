
# Rust Neural Network

A CPU-first neural network written in pure Rust.

The goal is to make neural networks accessible on ordinary CPUs,
without requiring expensive GPUs or cloud computing.

## MNIST Dataset Reader

This project currently reads the MNIST handwritten digit dataset.

- Training images: 60,000
- Image dimensions: 28 × 28
- Input features: 784
- Labels: 0–9

### Latest Run

<!-- MNIST-RESULTS-START -->
```text
MNIST Dataset Loaded!
Images: 60000
Labels: 60000
Image size: 28 x 28

First image label: 5

                            
                            
                            
                            
                            
                ==* +@%=    
        ..-+*%%%%%#*%%*:    
       .%%%%%%%%%%-::..     
        #%%%%%**%%          
        :+-%%#  .+          
           +%-              
           =%*              
            *%:             
            .%#+-           
             :%%%=          
              .*%%+         
                -%%*        
                 %%%:       
              .=*%%#        
            .+%%%%%*        
           =#%%%%#:         
         :#%%%%*:           
       *#%%%%*:             
    .*#%%%%%=               
    =%%%#==                 
                            
                            
                            

Image successfully decoded!
```
<!-- MNIST-RESULTS-END -->

## Roadmap

- [x] XOR neural network
- [x] MNIST dataset reader
- [ ] Matrix operations in Rust
- [ ] Neural network implementation
- [ ] Backpropagation
- [ ] CPU-based MNIST training
- [ ] Accuracy evaluation
