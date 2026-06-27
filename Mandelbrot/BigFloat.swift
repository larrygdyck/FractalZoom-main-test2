//
//  BigFloat.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import Foundation
import BigDecimal

struct BigFloat: CustomStringConvertible {
    var value: Foundation.Decimal
    
    init(_ value: Foundation.Decimal) {
        self.value = value
    }
    
    init(_ value: Double) {
        self.value = Foundation.Decimal(value)
    }
    
    init(_ value: Int) {
        self.value = Foundation.Decimal(value)
    }
    
    init(_ string: String) {
        self.value = Foundation.Decimal(string: string) ?? 0
    }
    
    var description: String {
        return NSDecimalNumber(decimal: value).description
    }
    
    var doubleValue: Double {
        return NSDecimalNumber(decimal: value).doubleValue
    }
    
    // Arithmetic operations
    static func + (lhs: BigFloat, rhs: BigFloat) -> BigFloat {
        var result = Foundation.Decimal()
        var l = lhs.value
        var r = rhs.value
        NSDecimalAdd(&result, &l, &r, .plain)
        return BigFloat(result)
    }
    
    static func - (lhs: BigFloat, rhs: BigFloat) -> BigFloat {
        var result = Foundation.Decimal()
        var l = lhs.value
        var r = rhs.value
        NSDecimalSubtract(&result, &l, &r, .plain)
        return BigFloat(result)
    }
    
    static func * (lhs: BigFloat, rhs: BigFloat) -> BigFloat {
        var result = Foundation.Decimal()
        var l = lhs.value
        var r = rhs.value
        NSDecimalMultiply(&result, &l, &r, .plain)
        return BigFloat(result)
    }
    
    static func / (lhs: BigFloat, rhs: BigFloat) -> BigFloat {
        var result = Foundation.Decimal()
        var l = lhs.value
        var r = rhs.value
        NSDecimalDivide(&result, &l, &r, .plain)
        return BigFloat(result)
    }
    
    // Comparison
    static func < (lhs: BigFloat, rhs: BigFloat) -> Bool {
        return lhs.value < rhs.value
    }
    
    static func > (lhs: BigFloat, rhs: BigFloat) -> Bool {
        return lhs.value > rhs.value
    }
    
    static func <= (lhs: BigFloat, rhs: BigFloat) -> Bool {
        return lhs.value <= rhs.value
    }
    
    static func >= (lhs: BigFloat, rhs: BigFloat) -> Bool {
        return lhs.value >= rhs.value
    }
    
    // Negate
    static prefix func - (value: BigFloat) -> BigFloat {
        var result = value.value
        result.negate()
        return BigFloat(result)
    }
    
    // Length squared for complex numbers
    func lengthSquared() -> BigFloat {
        return self * self
    }
}

struct ComplexBigFloat {
    var real: BigFloat
    var imaginary: BigFloat
    
    init(_ real: BigFloat, _ imaginary: BigFloat) {
        self.real = real
        self.imaginary = imaginary
    }
    
    init(_ real: Double, _ imaginary: Double) {
        self.real = BigFloat(real)
        self.imaginary = BigFloat(imaginary)
    }
    
    var lengthSquared: BigFloat {
        return real * real + imaginary * imaginary
    }
    
    var length: BigFloat {
        return BigFloat(sqrt(lengthSquared.doubleValue))
    }
    
    static func + (lhs: ComplexBigFloat, rhs: ComplexBigFloat) -> ComplexBigFloat {
        return ComplexBigFloat(lhs.real + rhs.real, lhs.imaginary + rhs.imaginary)
    }
    
    static func * (lhs: ComplexBigFloat, rhs: ComplexBigFloat) -> ComplexBigFloat {
        let real = lhs.real * rhs.real - lhs.imaginary * rhs.imaginary
        let imag = lhs.real * rhs.imaginary + lhs.imaginary * rhs.real
        return ComplexBigFloat(real, imag)
    }
}

struct BigDecimalFloat: CustomStringConvertible {
    var value: BigDecimal
    
    init(_ value: BigDecimal) {
        self.value = value
    }
    
    init(_ value: Double) {
        self.value = BigDecimal(value)
    }
    
    init(_ value: Int) {
        self.value = BigDecimal(value)
    }
    
    init(_ string: String) {
        self.value = BigDecimal(string) //?? BigDecimal(0)
    }
    
    var description: String {
        return value.asString()
    }
    
    var doubleValue: Double {
        return value.asDouble()
    }
    
    static func + (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> BigDecimalFloat {
        return BigDecimalFloat(lhs.value + rhs.value)
    }
    
    static func - (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> BigDecimalFloat {
        return BigDecimalFloat(lhs.value - rhs.value)
    }
    
    static func * (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> BigDecimalFloat {
        return BigDecimalFloat(lhs.value * rhs.value)
    }
    
    static func / (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> BigDecimalFloat {
        return BigDecimalFloat(lhs.value / rhs.value)
    }
    
    static func < (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> Bool {
        return lhs.value < rhs.value
    }
    
    static func > (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> Bool {
        return lhs.value > rhs.value
    }
    
    static func <= (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> Bool {
        return lhs.value <= rhs.value
    }
    
    static func >= (lhs: BigDecimalFloat, rhs: BigDecimalFloat) -> Bool {
        return lhs.value >= rhs.value
    }
    
    static prefix func - (value: BigDecimalFloat) -> BigDecimalFloat {
        return BigDecimalFloat(-value.value)
    }
    
    func lengthSquared() -> BigDecimalFloat {
        return self * self
    }
}

struct ComplexBigDecimalFloat {
    var real: BigDecimalFloat
    var imaginary: BigDecimalFloat
    
    init(_ real: BigDecimalFloat, _ imaginary: BigDecimalFloat) {
        self.real = real
        self.imaginary = imaginary
    }
    
    init(_ real: Double, _ imaginary: Double) {
        self.real = BigDecimalFloat(real)
        self.imaginary = BigDecimalFloat(imaginary)
    }
    
    var lengthSquared: BigDecimalFloat {
        return real * real + imaginary * imaginary
    }
    
    var length: BigDecimalFloat {
        return BigDecimalFloat(sqrt(lengthSquared.doubleValue))
    }
    
    static func + (lhs: ComplexBigDecimalFloat, rhs: ComplexBigDecimalFloat) -> ComplexBigDecimalFloat {
        return ComplexBigDecimalFloat(lhs.real + rhs.real, lhs.imaginary + rhs.imaginary)
    }
    
    static func * (lhs: ComplexBigDecimalFloat, rhs: ComplexBigDecimalFloat) -> ComplexBigDecimalFloat {
        let real = lhs.real * rhs.real - lhs.imaginary * rhs.imaginary
        let imag = lhs.real * rhs.imaginary + lhs.imaginary * rhs.real
        return ComplexBigDecimalFloat(real, imag)
    }
}
